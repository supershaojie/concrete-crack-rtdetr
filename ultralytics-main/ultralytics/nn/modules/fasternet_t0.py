# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Detection-only FasterNet-T0 with the three scales used by RT-DETR.

Architecture and forked outputs adapted from JierunChen/FasterNet at
https://github.com/JierunChen/FasterNet/tree/25b5dc75d047d61878dc59061d31ef4608507950
(cfg/fasternet_t0.yaml and models/fasternet.py). The source file carries this MIT notice:

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch
from torch import nn

from .conv import Conv


class FasterNetPartialConv3(nn.Module):
    """Use split_cat in both modes so the residual and bypass channels are always intact."""

    def __init__(self, channels):
        super().__init__()
        self.dim_conv3 = channels // 4
        self.dim_untouched = channels - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(self.dim_conv3, self.dim_conv3, 3, padding=1, bias=False)

    def forward(self, x):
        active, bypass = x.split((self.dim_conv3, self.dim_untouched), dim=1)
        return torch.cat((self.partial_conv3(active), bypass), dim=1)


class FasterNetBlock(nn.Module):
    """T0 spatial mixing and pointwise MLP, with zero drop path and no layer scale."""

    def __init__(self, channels):
        super().__init__()
        self.mlp = nn.Sequential(
            Conv(channels, 2 * channels, k=1, p=0, act=nn.GELU()),
            nn.Conv2d(2 * channels, channels, 1, bias=False),
        )
        self.spatial_mixing = FasterNetPartialConv3(channels)

    def forward(self, x):
        return x + self.mlp(self.spatial_mixing(x))


class FasterNetStage(nn.Module):
    """A fixed-depth sequence operating at a single resolution."""

    def __init__(self, channels, depth):
        super().__init__()
        self.blocks = nn.Sequential(*(FasterNetBlock(channels) for _ in range(depth)))

    def forward(self, x):
        return self.blocks(x)


class FasterNetT0(nn.Module):
    """RGB to P3/P4/P5. Only the detector reads the three output normalizations."""

    depths = (1, 2, 8, 2)
    out_indices = (2, 4, 6)
    out_channels = (80, 160, 320)

    def __init__(self):
        super().__init__()
        # Conv supplies a bias-free convolution and BN, eligible for BaseModel.fuse().
        self.patch_embed = Conv(3, 40, k=4, s=4, p=0, act=False)
        layers = [FasterNetStage(40, self.depths[0])]
        for channels, depth in zip(self.out_channels, self.depths[1:]):
            layers.append(Conv(channels // 2, channels, k=2, s=2, p=0, act=False))  # PatchMerging
            layers.append(FasterNetStage(channels, depth))
        self.stages = nn.Sequential(*layers)
        for index, channels in zip(self.out_indices, self.out_channels):
            self.add_module(f"norm{index}", nn.BatchNorm2d(channels))

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.trunc_normal_(module.weight, std=0.02)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def restore_bn_settings(self):
        """Keep the upstream BN defaults after Ultralytics applies its detector-wide settings."""
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps = 1e-5
                module.momentum = 0.1

    def forward(self, x):
        x = self.patch_embed(x)
        outputs = []
        for index, layer in enumerate(self.stages):
            x = layer(x)
            if index in self.out_indices:
                outputs.append(getattr(self, f"norm{index}")(x))
        return outputs
