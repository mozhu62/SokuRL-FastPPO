from itertools import product, permutations

import torch

from soku_iql.live.streaming_tcn import StreamingTCN
from soku_iql.live.graph_tcn import BatchCacheTCN
from .batched_actor_graph import capture_inference_graph
from .replay_precision import reject_policy_amp, assert_policy_precision


class BatchedStreamingTCN:
    """四行固定缓存按环境编号寻址，Graph 内完成缓存读取、推进和回写。"""

    lengths = (18, 8, 7, 6, 4, 3, 2, 1)

    @torch.inference_mode()
    def __init__(self, model, device, use_graph=True, amp=False, env_count=4):
        reject_policy_amp(amp)
        assert_policy_precision()
        self.model, self.device = model, device
        self.amp = bool(amp and device.type == "cuda")
        self.seeded = set()
        self.graphs = {}
        self.last_segments = []
        # 环境编号组合很少，提前放在 GPU；逐段创建 CUDA 索引会同步此前所有计算。
        self.env_indices = {ids: torch.tensor(ids, device=device)
            for count in range(1, env_count+1) for ids in permutations(range(env_count), count)}
        with torch.autocast(device.type, dtype=torch.float16, enabled=self.amp, cache_enabled=False):
            seed = StreamingTCN(model)
            seed.forward(torch.zeros(env_count, 1, model.input_dim, device=device))
            self.bank = {key: torch.zeros_like(value) for key, value in seed.cache.items()}
            if use_graph and device.type == "cuda":
                with torch.cuda.device(device):
                    for size, length in product(range(1, env_count + 1), (*self.lengths, model.context_frames)):
                        inputs = torch.zeros(size, length, model.input_dim, device=device)
                        ids = torch.arange(size, device=device)
                        core = BatchCacheTCN(model)
                        core.cache = {key: torch.zeros_like(value[:size]) for key, value in self.bank.items()}

                        def step():
                            if length == model.context_frames:
                                # 整窗播种不读取旧环境历史，只回写本批实际环境的缓存行。
                                for cache in core.cache.values():
                                    cache.zero_()
                            else:
                                for key, value in self.bank.items():
                                    torch.index_select(value, 0, ids, out=core.cache[key])
                            output = core.forward(inputs)
                            for key, value in self.bank.items():
                                value.index_copy_(0, ids, core.cache[key])
                            return output

                        graph, output = capture_inference_graph(step, device)
                        self.graphs[size, length] = (core, inputs, ids, graph, output)
            self.reset()

    @torch.inference_mode()
    def reset(self, env_id=None):
        if env_id is None:
            self.seeded.clear()
            for value in self.bank.values():
                value.zero_()
        else:
            self.seeded.discard(env_id)
            for value in self.bank.values():
                value[env_id].zero_()

    @torch.inference_mode()
    def forward(self, chunks):
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp, cache_enabled=False):
            return self._forward(chunks)

    def _eager(self, inputs, env_ids):
        ids = torch.tensor(env_ids, device=self.device)
        core = StreamingTCN(self.model)
        core.cache = {key: value.index_select(0, ids) for key, value in self.bank.items()}
        output = core.forward(inputs)
        for key, value in self.bank.items():
            value.index_copy_(0, ids, core.cache[key])
        return output

    def _replay(self, inputs, env_ids):
        _, buffer, ids, graph, output = self.graphs[len(env_ids), inputs.shape[1]]
        ids.copy_(self.env_indices[tuple(env_ids)])
        buffer.copy_(inputs)
        graph.replay()
        return output

    def _forward(self, chunks):
        outputs, paths = {}, {}
        self.last_segments = []
        # 首次完整窗口只播种一次，避免将 256 帧拆成大量小 Graph。
        seeds = {}
        for env_id, chunk in chunks.items():
            if env_id not in self.seeded:
                seeds.setdefault(len(chunk), []).append(env_id)
        for length, env_ids in seeds.items():
            inputs = torch.stack([chunks[i] for i in env_ids])
            seed_graph = bool(self.graphs) and length == self.model.context_frames
            output = self._replay(inputs, env_ids) if seed_graph else self._eager(inputs, env_ids)
            for row, env_id in enumerate(env_ids):
                outputs[env_id] = output[row, -1].clone()
                paths[env_id] = "central_window_seed_graph" if seed_graph else "central_window_seed"
            self.seeded.update(env_ids)
        offsets = {i: 0 for i in chunks if i not in outputs}
        while offsets:
            env_ids = list(offsets)
            available = min(len(chunks[i]) - offsets[i] for i in env_ids)
            length = next(n for n in self.lengths if n <= available) if self.graphs else available
            inputs = torch.stack([chunks[i][offsets[i]:offsets[i] + length] for i in env_ids])
            if self.graphs:
                output = self._replay(inputs, env_ids)
                path = "central_segment_graph"
            else:
                output = self._eager(inputs, env_ids)
                path = "central_incremental_batch"
            self.last_segments.append({"batch": len(env_ids), "frames": length})
            for row, env_id in enumerate(env_ids):
                offsets[env_id] += length
                if offsets[env_id] == len(chunks[env_id]):
                    # 固定输出会被下一次 replay 覆盖，仅最终帧需要独立保存。
                    outputs[env_id] = output[row, -1].clone()
                    paths[env_id] = path
                    del offsets[env_id]
        return outputs, paths
