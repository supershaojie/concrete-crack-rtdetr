# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""MobileNetV4-Conv-S detection stages at the project's fixed 1.5 width.

Native PyTorch implementation of Qin et al., arXiv:2404.10518v1, Table 10.
Topology references (Apache-2.0): TensorFlow Model Garden v2.20.0, Copyright
2025 The TensorFlow Authors, and timm v1.0.22, Copyright 2019 Ross Wightman.
See docs/LCBR_B3_MOBILENETV4.md for endpoint and padding choices.
"""

import math

from torch import nn

from .conv import Conv


class MobileNetV4UIB(nn.Module):
    """Universal inverted bottleneck with downsampling confined to the middle DW."""

    def __init__(self, c1, c2, k1, k2, stride, expansion):
        super().__init__()
        if stride != 1 and not k2:
            raise ValueError("A strided UIB requires a middle depthwise convolution")
        hidden = c1 * expansion
        self.start_dw = Conv(c1, c1, k1, g=c1, act=False) if k1 else nn.Identity()
        self.expand = Conv(c1, hidden, 1, act=nn.ReLU())
        self.middle_dw = Conv(hidden, hidden, k2, stride, g=hidden, act=nn.ReLU()) if k2 else nn.Identity()
        self.project = Conv(hidden, c2, 1, act=False)
        self.use_residual = stride == 1 and c1 == c2

    def forward(self, x):
        y = self.project(self.middle_dw(self.expand(self.start_dw(x))))
        return y + x if self.use_residual else y


class MobileNetV4ConvSmall(nn.Module):
    """One RGB pass, returning the three spatial endpoints before the classification tail."""

    out_channels = (96, 144, 192)

    def __init__(self, width_mult=1.5):
        super().__init__()
        if width_mult != 1.5:
            raise ValueError("B3 fixes MobileNetV4-Conv-S at width_mult=1.5")
        self.width_mult = width_mult
        # Widths below are final. Conv uses bias=False, BN and symmetric k//2 padding.
        self.stem = Conv(3, 48, 3, 2, act=nn.ReLU())
        self.stage1 = nn.Sequential(Conv(48, 48, 3, 2, act=nn.ReLU()), Conv(48, 48, 1, act=nn.ReLU()))
        self.stage2 = nn.Sequential(Conv(48, 144, 3, 2, act=nn.ReLU()), Conv(144, 96, 1, act=nn.ReLU()))
        self.stage3 = nn.Sequential(
            MobileNetV4UIB(96, 144, 5, 5, 2, 3),
            *(MobileNetV4UIB(144, 144, 0, 3, 1, 2) for _ in range(4)),
            MobileNetV4UIB(144, 144, 3, 0, 1, 4),
        )
        self.stage4 = nn.Sequential(
            MobileNetV4UIB(144, 192, 3, 3, 2, 6),
            MobileNetV4UIB(192, 192, 5, 5, 1, 4),
            MobileNetV4UIB(192, 192, 0, 5, 1, 4),
            MobileNetV4UIB(192, 192, 0, 5, 1, 3),
            *(MobileNetV4UIB(192, 192, 0, 3, 1, 4) for _ in range(2)),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                fan_out = math.prod(m.kernel_size) * m.out_channels / m.groups
                nn.init.normal_(m.weight, std=math.sqrt(2 / fan_out))
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def restore_bn_settings(self):
        """Local override after DetectionModel applies its detector-wide BN defaults."""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = 1e-5, 0.1

    def forward(self, x):
        p3 = self.stage2(self.stage1(self.stem(x)))
        p4 = self.stage3(p3)
        return p3, p4, self.stage4(p4)
