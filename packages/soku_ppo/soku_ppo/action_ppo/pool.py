from copy import deepcopy
from pathlib import Path
import random
import torch
from .model import contract


class OpponentPool:
    def __init__(self, output, actor, seed, recent=4, max_old=12):
        self.path = Path(output) / "opponents"
        self.path.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(seed)
        self.recent, self.max_old = recent, max_old
        self.files = sorted(self.path.glob("policy_*.pt"))
        if not self.files:
            self.save(actor, 0)

    def save(self, actor, version):
        path = self.path / f"policy_{version:08d}.pt"
        if not path.exists():
            torch.save({"contract": contract(actor), "weights": {k: v.detach().cpu() for k, v in actor.state_dict().items()}}, path)
            self.files.append(path)
            self.files.sort()

    def sample(self, current):
        # 类别等概率，类别内均匀抽样；历史文件保留，内存只装入本场对手。
        recent = self.files[-self.recent:]
        old = self.files[:-self.recent]
        if len(old) > self.max_old:
            old = [old[i * (len(old) - 1) // (self.max_old - 1)] for i in range(self.max_old)]
        groups = [("current", None), ("recent", recent)]
        if old:
            groups.append(("older", old))
        name, candidates = self.rng.choice(groups)
        model = deepcopy(current).cpu().eval()
        if candidates:
            path = self.rng.choice(candidates)
            data = torch.load(path, map_location="cpu", weights_only=True)
            if data["contract"] != contract(current):
                raise ValueError("对手池只接受相同稳定动作 ID 与观测 输入输出合同")
            model.load_state_dict(data["weights"])
            name += ":" + path.name
        for p in model.parameters():
            p.requires_grad_(False)
        return model, name
