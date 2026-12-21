"""双方对象分别池化；空槽不参与均值、最大值或偏置计算。"""
import torch
from torch import nn
from .projectiles import OBJECT_ACTION_PAD, OBJECT_BLOCK_PAD, OBJECT_FEATURES


OBJECT_ENCODING_SIZE = 128


class ObjectEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.action = nn.Embedding(OBJECT_ACTION_PAD + 1, 16, padding_idx=OBJECT_ACTION_PAD)
        self.block = nn.Embedding(OBJECT_BLOCK_PAD + 1, 8, padding_idx=OBJECT_BLOCK_PAD)
        self.entity = nn.Sequential(nn.Linear(len(OBJECT_FEATURES) + 24, 32), nn.SiLU(),
                                    nn.Linear(32, 32), nn.SiLU())

    def forward(self, numeric, category, mask):
        values = torch.cat((numeric.float(), self.action(category[..., 0].long()),
                            self.block(category[..., 1].long())), -1)
        encoded = self.entity(values) * mask[..., None].to(values.dtype)
        mean = encoded.sum(-2) / mask.sum(-1, keepdim=True).clamp_min(1).to(encoded.dtype)
        maximum = encoded.masked_fill(~mask[..., None], torch.finfo(encoded.dtype).min).amax(-2)
        maximum = torch.where(mask.any(-1, keepdim=True), maximum, torch.zeros_like(maximum))
        return torch.cat((mean, maximum), -1).flatten(-2)
