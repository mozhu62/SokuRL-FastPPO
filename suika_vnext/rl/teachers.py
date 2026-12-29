"""冻结教师仅消费学习器的真实观测，状态按教师和对局槽位隔离。"""
from __future__ import annotations

from pathlib import Path
import torch

from ..model import LiveStateVNext, SuikaPolicyVNext
from ..training.checkpoint import load_bc_checkpoint


@torch.no_grad()
def advance_teacher(net, states, keys, x_chunks, reset, round_reset, *, keep_initial=False):
    """输入按流优先排列。每次并行推进同一时段，不能把不同时间块当成独立对局。"""
    if net is None:
        return None, None
    n, length = reset.shape
    streams = len(keys)
    chunks = n // streams
    for key in keys:
        if key not in states:
            states[key] = net.init_live_state(1, device=reset.device, dtype=torch.float32)
    start = [states[key] for key in keys]
    kv = None
    if start[0].kv_cache is not None:
        kv = tuple(torch.cat([s.kv_cache[i] for s in start]) for i in range(4))
    state = LiveStateVNext(rglru_h=torch.cat([s.rglru_h for s in start]), kv_cache=kv)
    inputs = {k:v.view(streams, chunks, length, *v.shape[2:]) for k,v in x_chunks.items()}
    initial, cores = [], []
    for j in range(chunks):
        if keep_initial:
            initial.append(state.clone())
        core, _, _, out = net.forward_sequence(
            {k:v[:,j] for k,v in inputs.items()}, extra_dropout_p=0.,
            reset_mask=reset.view(streams,chunks,length)[:,j],
            round_reset_mask=round_reset.view(streams,chunks,length)[:,j],
            state_init=state, return_state=True)
        cores.append(core)
        state = out["next_state"]
    for i,key in enumerate(keys):
        cache = None if state.kv_cache is None else tuple(v[i:i+1].clone() for v in state.kv_cache)
        states[key] = LiveStateVNext(rglru_h=state.rglru_h[i:i+1].clone(), kv_cache=cache)
    init = None
    if keep_initial:
        cache = None
        if initial[0].kv_cache is not None:
            cache = tuple(torch.stack([s.kv_cache[i] for s in initial], dim=1).flatten(0,1) for i in range(4))
        init = LiveStateVNext(rglru_h=torch.stack([s.rglru_h for s in initial], dim=1).flatten(0,1),
                              kv_cache=cache)
    return torch.stack(cores, dim=1).reshape(n,length,-1), init


class TeacherBank:
    def __init__(self, cfg, human, device):
        self.cfg, self.human, self.device = cfg, human, torch.device(device)
        self.primary_states, self.secondary_states, self.entropy_states = {}, {}, {}
        self.primary = self.secondary = self.entropy_ref = None
        self._models = {}
        self.bind()

    def _get(self, path):
        path = Path(path or self.cfg.anchor_ckpt).resolve()
        if path not in self._models:
            device = next(self.human.parameters()).device
            if (path == Path(self.cfg.anchor_ckpt).resolve() and device.type == self.device.type
                    and self.device.index in (None, device.index)):
                model = self.human
            else:
                pkg = load_bc_checkpoint(path, map_location="cpu", expected_cfg=self.human.cfg)
                # 增减教师不改变学习器的随机数序列。
                with torch.random.fork_rng(devices=[]):
                    model = SuikaPolicyVNext(self.human.cfg)
                model.load_state_dict(pkg["model"], strict=True)
                model.to(self.device)
            self._models[path] = model.eval().requires_grad_(False)
        return self._models[path]

    def clear_states(self):
        self.primary_states.clear()
        self.secondary_states.clear()
        self.entropy_states.clear()

    def bind(self):
        """只在阶段边界换教师。保留相同权重，丢弃前一个角色的所有记忆。"""
        self.clear_states()
        self.primary = self._get(self.cfg.kl_teacher_ckpt) if self.cfg.kl_coef else None
        self.secondary = self._get(self.cfg.secondary_kl_teacher_ckpt) if self.cfg.secondary_kl_coef else None
        self.release_entropy()

    def release_entropy(self):
        self.entropy_ref = None
        self.entropy_states.clear()
        self._models = {p:m for p,m in self._models.items() if m is self.primary or m is self.secondary}

    def prepare(self, keys, x, reset, rounds, *, calibrate):
        args = keys, x, reset, rounds
        primary, init = advance_teacher(self.primary, self.primary_states, *args, keep_initial=True)
        secondary, _ = advance_teacher(self.secondary, self.secondary_states, *args)
        entropy = None
        if calibrate:
            self.entropy_ref = self._get(self.cfg.entropy_ref_ckpt)
            if self.entropy_ref is self.primary:
                entropy = primary
            elif self.entropy_ref is self.secondary:
                entropy = secondary
            else:
                entropy, _ = advance_teacher(self.entropy_ref, self.entropy_states, *args)
        return primary, init, secondary, entropy
