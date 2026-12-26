"""Dual-view DINOv3 ConvNeXt inference. Imported only for 20 nm scans."""
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel


class TipNetwork(nn.Module):
    """Use statistics from the three fine-scale stages of the trained backbone."""

    def __init__(self, config_dir: Path, weights: BinaryIO):
        super().__init__()
        config = AutoConfig.from_pretrained(config_dir, local_files_only=True)
        self.base = AutoModel.from_config(config).stages[:3]
        width = 2 * sum(config.hidden_sizes[:3])
        self.head = nn.Sequential(nn.BatchNorm1d(width), nn.Dropout(.3), nn.Linear(width, 1))
        self.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device, memory_format=torch.channels_last).eval()

    def forward(self, image):
        features = []
        for stage in self.base:
            image = stage(image)
            std, mean = torch.std_mean(image.float(), dim=(2, 3), correction=0)
            features.extend((mean, std))
        return self.head(torch.cat(features, 1)).flatten()

    @torch.inference_mode()
    def score(self, image: np.ndarray) -> float:
        gray = torch.as_tensor(image, device=self.device).float() / 255
        # The two views and four rotations are the same ones used for validation.
        x = torch.stack([gray.rot90(k) for k in range(4)])[:, None]
        smooth = _blur(x, 1)
        fine = torch.cat([x, _contrast(smooth - _blur(x, 4)), _contrast(smooth - _blur(x, 12))], 1)
        mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
        std = x.new_tensor([.229, .224, .225])[None, :, None, None]
        batch = torch.cat([(view - mean) / std for view in (x, fine)])
        bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = self(batch.contiguous(memory_format=torch.channels_last))
        score = logits.float().mean().sigmoid().item()
        if not np.isfinite(score):
            raise ValueError("Invalid double-tip score")
        return score


def _blur(image, sigma):
    radius = 3 * sigma
    grid = torch.arange(-radius, radius + 1, device=image.device, dtype=torch.float)
    weights = torch.softmax(-.5 * (grid / sigma) ** 2, 0)
    padded = F.pad(image, [radius] * 4, mode="reflect")
    tmp = F.conv2d(padded, weights[None, None, :, None])
    return F.conv2d(tmp, weights[None, None, None, :])


def _contrast(image):
    return (.5 + .19 * image / image.std((2, 3), keepdim=True).clamp(min=.01)).clamp(0, 1)
