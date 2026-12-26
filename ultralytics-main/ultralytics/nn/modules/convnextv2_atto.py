# Copyright (c) Meta Platforms, Inc. and affiliates.
# Dense ConvNeXt V2 adaptation. See docs/ConvNeXtV2-MIT.txt.
"""Project-specific ConvNeXt V2 Atto ×0.8 feature extractor for LCBR B5."""

import torch
from torch import nn


class ConvNeXtV2LayerNorm(nn.LayerNorm):
    """Apply affine LayerNorm over C at each location of an NCHW tensor."""

    def __init__(self, channels):
        super().__init__(channels, eps=1e-6)

    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class ConvNeXtV2GRN(nn.Module):
    """Normalize spatial responses within each NHWC sample, including zero-norm channels."""

    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, channels))

    def forward(self, x):
        # A vector norm has a defined zero subgradient. Keep FP64 for numerical audits.
        z = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        magnitude = torch.linalg.vector_norm(z, ord=2, dim=(1, 2), keepdim=True)
        response = magnitude / (magnitude.mean(dim=-1, keepdim=True) + 1e-6)
        return (z + self.gamma * (z * response) + self.beta).to(x.dtype)


class ConvNeXtV2Block(nn.Module):
    """Depthwise spatial mixing followed by an NHWC expansion and GRN."""

    def __init__(self, channels):
        super().__init__()
        hidden = 4 * channels
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pwconv1 = nn.Linear(channels, hidden)
        self.act = nn.GELU()
        self.grn = ConvNeXtV2GRN(hidden)
        self.pwconv2 = nn.Linear(hidden, channels)

    def forward(self, x):
        y = self.norm(self.dwconv(x).movedim(1, -1))
        y = self.grn(self.act(self.pwconv1(y)))
        return x + self.pwconv2(y).movedim(-1, 1)


class ConvNeXtV2AttoBackbone(nn.Module):
    """Fixed Atto ×0.8. Return the stage 2–4 residuals before any transition norm."""

    width_mult = 0.8
    drop_path_rate = 0.0
    dims = (32, 64, 128, 256)
    depths = (2, 2, 6, 2)
    out_channels = dims[1:]

    def __init__(self):
        super().__init__()
        first = self.dims[0]
        stem = nn.Sequential(nn.Conv2d(3, first, 4, stride=4), ConvNeXtV2LayerNorm(first))
        self.downsample_layers = nn.ModuleList([stem])
        for cin, cout in zip(self.dims, self.out_channels):
            self.downsample_layers.append(
                nn.Sequential(ConvNeXtV2LayerNorm(cin), nn.Conv2d(cin, cout, 2, stride=2))
            )
        self.stages = nn.ModuleList(
            nn.Sequential(*(ConvNeXtV2Block(c) for _ in range(depth)))
            for c, depth in zip(self.dims, self.depths)
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(layer):
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        features = []
        for i, (downsample, stage) in enumerate(zip(self.downsample_layers, self.stages)):
            x = stage(downsample(x))
            if i > 0:
                features.append(x)
        return tuple(features)
