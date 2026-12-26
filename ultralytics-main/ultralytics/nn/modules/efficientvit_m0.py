# Architecture reference: microsoft/Cream @ 4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9
# EfficientViT/downstream/efficientvit.py, Copyright (c) 2022 Microsoft, Xinyu Liu.
# MIT License, Copyright (c) Microsoft Corporation. See docs/LCBR_B4_EFFICIENTVIT_M0.md.
"""EfficientViT-M0 for RT-DETR. Keep the full stem but use strides 2, 2, 2, 1."""

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ("EfficientViTM0Backbone",)

WINDOW = 7
Q_KERNELS = (7, 5, 3, 3)  # downstream preset, not the classification factory


class EViTConvBN(nn.Module):
    def __init__(self, src, dst, kernel=1, stride=1, groups=1, zero=False):
        super().__init__()
        self.conv = nn.Conv2d(src, dst, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(dst)
        if zero:
            nn.init.zeros_(self.bn.weight)

    def forward(self, x):
        x = self.conv(x)
        return self.bn(x) if hasattr(self, "bn") else x

    def fuse(self):
        if hasattr(self, "bn"):
            self.conv = nn.utils.fuse_conv_bn_eval(self.conv.eval(), self.bn.eval()).requires_grad_(False)
            del self.bn


class EViTFFN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.expand = EViTConvBN(channels, channels * 2)
        self.project = EViTConvBN(channels * 2, channels, zero=True)

    def forward(self, x):
        return self.project(F.relu(self.expand(x)))


class EViTSE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Conv2d(channels, channels // 4, 1)
        self.expand = nn.Conv2d(channels // 4, channels, 1)

    def forward(self, x):
        gate = self.expand(F.relu(self.reduce(x.mean((2, 3), keepdim=True))))
        return x * gate.sigmoid()


class EViTPatchMerging(nn.Module):
    def __init__(self, src, dst):
        super().__init__()
        hidden = 4 * src
        self.expand = EViTConvBN(src, hidden)
        self.dw = EViTConvBN(hidden, hidden, 3, 2, groups=hidden)
        self.se = EViTSE(hidden)
        self.project = EViTConvBN(hidden, dst)

    def forward(self, x):
        x = F.relu(self.expand(x))
        return self.project(self.se(F.relu(self.dw(x))))


class EViTResidualPair(nn.Sequential):
    """Transition DW starts with unit gamma, unlike the two DW branches in a main block."""

    def __init__(self, channels):
        super().__init__(EViTConvBN(channels, channels, 3, groups=channels), EViTFFN(channels))

    def forward(self, x):
        for branch in self:
            x = x + branch(x)
        return x


class EViTTransition(nn.Module):
    def __init__(self, src, dst):
        super().__init__()
        self.pre = EViTResidualPair(src)
        self.merge = EViTPatchMerging(src, dst)
        self.post = EViTResidualPair(dst)

    def forward(self, x):
        return self.post(self.merge(self.pre(x)))


def partition_windows(x):
    """NCHW to row-major, non-overlapping 7x7 windows. No attention mask."""
    b, c, h, w = x.shape
    x = F.pad(x, (0, -w % WINDOW, 0, -h % WINDOW))
    rows, cols = x.shape[-2] // WINDOW, x.shape[-1] // WINDOW
    tiles = x.reshape(b, c, rows, WINDOW, cols, WINDOW)
    return tiles.permute(0, 2, 4, 1, 3, 5).reshape(-1, c, WINDOW, WINDOW)


def reverse_windows(windows, h, w):
    rows, cols = (h + WINDOW - 1) // WINDOW, (w + WINDOW - 1) // WINDOW
    c = windows.shape[1]
    tiles = windows.reshape(-1, rows, cols, c, WINDOW, WINDOW)
    x = tiles.permute(0, 3, 1, 4, 2, 5).reshape(-1, c, rows * WINDOW, cols * WINDOW)
    return x[:, :, :h, :w].contiguous()


class EViTCGA(nn.Module):
    """Cascaded group attention for one batch of 49-token windows."""

    def __init__(self, channels):
        super().__init__()
        self.value_dim = channels // 4
        self.qkvs = nn.ModuleList(EViTConvBN(self.value_dim, 32 + self.value_dim) for _ in Q_KERNELS)
        self.dws = nn.ModuleList(EViTConvBN(16, 16, k, groups=16) for k in Q_KERNELS)
        self.proj = nn.Sequential(nn.ReLU(), EViTConvBN(channels, channels, zero=True))
        self.attention_biases = nn.Parameter(torch.zeros(4, WINDOW**2))
        positions = torch.arange(WINDOW**2)
        row, col = positions // WINDOW, positions % WINDOW
        offsets = (row[:, None] - row).abs() * WINDOW + (col[:, None] - col).abs()
        self.register_buffer("attention_bias_idxs", offsets)

    @staticmethod
    def attend(q, k, v, bias):
        # Keep the logits and accumulation stable under AMP. Convolutions still use autocast.
        with torch.autocast(device_type=q.device.type, enabled=False):
            dtype = torch.float32 if v.dtype in (torch.float16, torch.bfloat16) else v.dtype
            scores = torch.bmm(q.transpose(1, 2).to(dtype), k.to(dtype)) * 0.25
            weights = torch.softmax(scores + bias.to(dtype), dim=-1)
            return torch.bmm(v.to(dtype), weights.transpose(1, 2)).to(v.dtype)

    def forward(self, x):
        # Index live parameters in both modes so that EMA updates and reloads take effect immediately.
        bias = self.attention_biases[:, self.attention_bias_idxs]
        heads = []
        for i, (group, qkv, dw) in enumerate(zip(x.chunk(4, dim=1), self.qkvs, self.dws)):
            features = group if i == 0 else group + heads[-1]
            q, k, v = qkv(features).split((16, 16, self.value_dim), dim=1)
            y = self.attend(dw(q).flatten(2), k.flatten(2), v.flatten(2), bias[i])
            heads.append(y.reshape_as(v))
        return self.proj(torch.cat(heads, dim=1))


class EViTWindowAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cga = EViTCGA(channels)

    def forward(self, x):
        h, w = x.shape[-2:]
        if h == w == WINDOW:
            return self.cga(x)
        return reverse_windows(self.cga(partition_windows(x)), h, w)


class EViTBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dw0 = EViTConvBN(channels, channels, 3, groups=channels, zero=True)
        self.ffn0 = EViTFFN(channels)
        self.attn = EViTWindowAttention(channels)
        self.dw1 = EViTConvBN(channels, channels, 3, groups=channels, zero=True)
        self.ffn1 = EViTFFN(channels)

    def forward(self, x):
        x = x + self.dw0(x)
        x = x + self.ffn0(x)
        x = x + self.attn(x)
        x = x + self.dw1(x)
        return x + self.ffn1(x)


class EfficientViTM0Backbone(nn.Module):
    """Single-pass M0 x1.0, tapping each stage before the next transition."""

    out_channels = (64, 128, 192)
    out_strides = (8, 16, 32)

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            EViTConvBN(3, 8, 3, 2), nn.ReLU(),
            EViTConvBN(8, 16, 3, 2), nn.ReLU(),
            EViTConvBN(16, 32, 3, 2), nn.ReLU(),
            EViTConvBN(32, 64, 3, 1),
        )
        self.stages = nn.ModuleList()
        self.transitions = nn.ModuleList()
        for i, (c, depth) in enumerate(zip(self.out_channels, (1, 2, 3))):
            if i:
                self.transitions.append(EViTTransition(self.out_channels[i - 1], c))
            self.stages.append(nn.Sequential(*(EViTBlock(c) for _ in range(depth))))

    def restore_bn_settings(self):
        """Undo the detector's BN hyperparameter override only inside this backbone."""
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps, module.momentum = 1e-5, 0.1

    def fuse(self):
        for module in self.modules():
            if isinstance(module, EViTConvBN):
                module.fuse()

    def forward(self, x):
        p3 = self.stages[0](self.stem(x))
        p4 = self.stages[1](self.transitions[0](p3))
        p5 = self.stages[2](self.transitions[1](p4))
        return p3, p4, p5
