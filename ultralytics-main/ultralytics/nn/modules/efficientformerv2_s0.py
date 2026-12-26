"""B6 EfficientFormerV2-S0 x0.75 detection backbone, widths (24, 40, 72, 136).

Adapted from Snap Research EfficientFormer, detection/backbonev2.py at
d01da426243a38303d0a35d01fc928b0e37d38d3. Copyright (c) 2022 Snap Inc.
See docs/licenses/EfficientFormer-LICENSE.txt for the upstream notices.
Changes include fixed widths, 640-based dynamic relative bias, trainable BN,
three raw outputs and deployment fusion. No dependency on the upstream package.
"""

import torch
from torch import nn
from torch.nn import functional as F


class EFV2ConvBN(nn.Sequential):
    """Only these adjacent pairs can be folded. All convolutions start with a bias."""

    def __init__(self, cin, cout, kernel=1, stride=1, groups=1):
        super().__init__(
            nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=True),
            nn.BatchNorm2d(cout),
        )

    def fuse(self):
        if len(self) == 2:
            self[0] = nn.utils.fuse_conv_bn_eval(self[0], self[1])
            del self[1]


class EFV2RelativeAttention(nn.Module):
    num_heads = 8

    def __init__(self, stride):
        super().__init__()
        # Q is 20x20 at 640. For downsampling, each query is on every second key.
        width = 20 * stride
        q = torch.arange(400, dtype=torch.long)[:, None]
        k = torch.arange(width**2, dtype=torch.long)[None, :]
        rows = (stride * (q // 20) - k // width).abs()
        cols = (stride * (q % 20) - k % width).abs()
        self.register_buffer("attention_bias_idxs", rows * width + cols, persistent=False)
        self.attention_biases = nn.Parameter(torch.zeros(self.num_heads, width**2))

    def relative_bias(self, nq, nk):
        bias = self.attention_biases[:, self.attention_bias_idxs].unsqueeze(0)
        if bias.shape[-2:] != (nq, nk):
            bias = F.interpolate(bias, size=(nq, nk), mode="bicubic", align_corners=False)
        return bias

    def heads(self, x):
        return x.reshape(x.shape[0], self.num_heads, -1, x.shape[2] * x.shape[3])


class EFV2Attention4D(EFV2RelativeAttention):
    key_dim = 32
    d = 128

    def __init__(self, dim, reduce):
        super().__init__(stride=1)
        self.stride_conv = EFV2ConvBN(dim, dim, 3, 2, dim) if reduce else None
        self.q = EFV2ConvBN(dim, 256)
        self.k = EFV2ConvBN(dim, 256)
        self.v = EFV2ConvBN(dim, 1024)
        self.v_local = EFV2ConvBN(1024, 1024, 3, 1, 1024)
        self.talking_head1 = nn.Conv2d(8, 8, 1)
        self.talking_head2 = nn.Conv2d(8, 8, 1)
        self.proj = nn.Sequential(nn.GELU(), EFV2ConvBN(1024, dim))

    def forward(self, x):
        size = x.shape[-2:]
        if self.stride_conv is not None:
            x = self.stride_conv(x)
        q = self.heads(self.q(x)).transpose(-1, -2)
        k = self.heads(self.k(x))
        v = self.v(x)
        local = self.v_local(v)
        scores = (q @ k) * (self.key_dim**-0.5) + self.relative_bias(q.size(-2), k.size(-1))
        weights = self.talking_head2(self.talking_head1(scores).softmax(dim=-1))
        global_v = weights @ self.heads(v).transpose(-1, -2)
        out = global_v.transpose(-1, -2).reshape_as(local) + local
        if self.stride_conv is not None:
            out = F.interpolate(out, size=size, mode="bilinear", align_corners=False)
        return self.proj(out)


class EFV2LGQuery(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pool = nn.AvgPool2d(1, 2, 0)
        self.local = nn.Conv2d(dim, dim, 3, 2, 1, groups=dim)
        self.proj = EFV2ConvBN(dim, 128)

    def forward(self, x):
        return self.proj(self.local(x) + self.pool(x))


class EFV2Attention4DDownsample(EFV2RelativeAttention):
    key_dim = 16
    d = 64

    def __init__(self, dim, out_dim):
        super().__init__(stride=2)
        self.q = EFV2LGQuery(dim)
        self.k = EFV2ConvBN(dim, 128)
        self.v = EFV2ConvBN(dim, 512)
        self.v_local = EFV2ConvBN(512, 512, 3, 2, 512)
        self.proj = nn.Sequential(nn.GELU(), EFV2ConvBN(512, out_dim))

    def forward(self, x):
        q = self.heads(self.q(x)).transpose(-1, -2)
        k = self.heads(self.k(x))
        v = self.v(x)
        local = self.v_local(v)
        scores = (q @ k) * (self.key_dim**-0.5) + self.relative_bias(q.size(-2), k.size(-1))
        global_v = scores.softmax(dim=-1) @ self.heads(v).transpose(-1, -2)
        return self.proj(global_v.transpose(-1, -2).reshape_as(local) + local)


class EFV2Transition(nn.Module):
    def __init__(self, cin, cout, downsample_attention):
        super().__init__()
        self.attn = EFV2Attention4DDownsample(cin, cout) if downsample_attention else None
        self.conv = EFV2ConvBN(cin, cout, 3, 2)

    def forward(self, x):
        y = self.conv(x)
        return y if self.attn is None else self.attn(x) + y


class EFV2Mlp(nn.Module):
    def __init__(self, dim, ratio):
        super().__init__()
        hidden = dim * ratio
        self.fc1 = EFV2ConvBN(dim, hidden)
        self.fc2 = EFV2ConvBN(hidden, dim)
        for pair in (self.fc1, self.fc2):
            nn.init.trunc_normal_(pair[0].weight, std=0.02)
            nn.init.zeros_(pair[0].bias)
        # Snap creates the depthwise convolution after initializing the pointwise pair.
        self.mid = EFV2ConvBN(hidden, hidden, 3, 1, hidden)
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.act(self.mid(self.act(self.fc1(x)))))


class EFV2Block(nn.Module):
    def __init__(self, dim, ratio, attention=False, reduce=False):
        super().__init__()
        self.token_mixer = EFV2Attention4D(dim, reduce) if attention else None
        self.mlp = EFV2Mlp(dim, ratio)
        if attention:
            self.layer_scale_1 = nn.Parameter(torch.full((dim, 1, 1), 1e-5))
        self.layer_scale_2 = nn.Parameter(torch.full((dim, 1, 1), 1e-5))

    def forward(self, x):
        if self.token_mixer is not None:
            x = x + self.layer_scale_1 * self.token_mixer(x)
        return x + self.layer_scale_2 * self.mlp(x)


class EfficientFormerV2S0Backbone(nn.Module):
    """Single-pass B6 backbone. Widths are already rounded half-up to multiples of eight."""

    widths = (24, 40, 72, 136)
    out_channels = widths[1:]
    ratios = ((4, 4), (4, 4), (4, 3, 3, 3, 4, 4), (4, 3, 3, 4))
    out_indices = (2, 4, 6)
    width_mult, divisor = 0.75, 8
    vit_num = 2

    def __init__(self, init_cfg=None, pretrained=None):
        super().__init__()
        if init_cfg is not None or pretrained is not None:
            raise ValueError("B6 requires random initialization")
        self.stem = nn.Sequential(EFV2ConvBN(3, 12, 3, 2), nn.GELU(), EFV2ConvBN(12, 24, 3, 2), nn.GELU())
        self.network = nn.ModuleList()
        for stage, (dim, ratios) in enumerate(zip(self.widths, self.ratios)):
            if stage:
                self.network.append(EFV2Transition(self.widths[stage - 1], dim, stage == 3))
            blocks = []
            for index, ratio in enumerate(ratios):
                use_attn = stage >= 2 and index >= len(ratios) - self.vit_num
                blocks.append(EFV2Block(dim, ratio, attention=use_attn, reduce=stage == 2))
            self.network.append(nn.Sequential(*blocks))

    def restore_bn_settings(self):
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps, module.momentum = 1e-5, 0.1

    def fuse(self):
        self.eval()
        for module in self.modules():
            if isinstance(module, EFV2ConvBN):
                module.fuse()
        return self

    def forward(self, x):
        x = self.stem(x)
        outputs = []
        for i, layer in enumerate(self.network):
            x = layer(x)
            if i in self.out_indices:
                outputs.append(x)
        return tuple(outputs)
