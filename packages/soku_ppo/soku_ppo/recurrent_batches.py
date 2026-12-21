from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RecurrentBatch:
    indices: torch.Tensor
    valid: torch.Tensor
    loss_mask: torch.Tensor


def _sequences(boundary: torch.Tensor, sequence_length: int) -> list[torch.Tensor]:
    result: list[torch.Tensor] = []
    start = 0
    for index in range(len(boundary)):
        full = index - start + 1 >= sequence_length
        if full or bool(boundary[index]):
            result.append(torch.arange(start, index + 1, dtype=torch.long))
            start = index + 1
    if start < len(boundary):
        result.append(torch.arange(start, len(boundary), dtype=torch.long))
    return result


def recurrent_batches(
    boundary: torch.Tensor,
    sequence_length: int,
    minibatch_size: int,
    generator: torch.Generator,
    burn_in: int = 0,
) -> list[RecurrentBatch]:
    """只在连续轨迹内部切片，批次内使用掩码填充，避免跨小局传播记忆。"""
    boundary = boundary.cpu().bool()
    sequences = _sequences(boundary, sequence_length)
    segment_starts = torch.zeros(len(boundary), dtype=torch.long)
    start = 0
    for index in range(len(boundary)):
        segment_starts[index] = start
        if bool(boundary[index]):
            start = index + 1
    contexts = []
    for sequence in sequences:
        first = int(sequence[0])
        context_start = max(int(segment_starts[first]), first - burn_in)
        contexts.append((torch.arange(context_start, int(sequence[-1]) + 1), first - context_start))
    order = torch.randperm(len(sequences), generator=generator).tolist()
    groups = []
    current = []
    width = 0
    for index in order:
        sequence = contexts[index]
        padded_width = max(width, len(sequence[0]))
        # 显存取决于填充后的 B×T，而不是有效步数之和；大量短片段也不能突破预算。
        if current and (len(current) + 1) * padded_width > minibatch_size:
            groups.append(current)
            current, width = [], 0
        current.append(sequence)
        width = max(width, len(sequence[0]))
    if current:
        groups.append(current)

    batches = []
    for group in groups:
        width = max(len(sequence) for sequence, _ in group)
        indices = torch.zeros((len(group), width), dtype=torch.long)
        valid = torch.zeros((len(group), width), dtype=torch.bool)
        loss_mask = torch.zeros_like(valid)
        for row, (sequence, prefix) in enumerate(group):
            indices[row, :len(sequence)] = sequence
            valid[row, :len(sequence)] = True
            loss_mask[row, prefix:len(sequence)] = True
        batches.append(RecurrentBatch(indices=indices, valid=valid, loss_mask=loss_mask))
    return batches
