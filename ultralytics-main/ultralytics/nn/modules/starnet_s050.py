"""StarNet-S050 detection stages adapted from Xu Ma's Rewrite the Stars (Apache-2.0).

https://github.com/ma-xu/Rewrite-the-Stars/blob/f5b6085e9a5577dec3804a8a0a3933bca6c6c7a3/imagenet/starnet.py
See starnet_s050.LICENSE. Changes for RT-DETR: expose individual stages, omit the
classification tail and timm registry, and support the local Conv fusion path.
"""

from torch import nn

from .conv import Conv


class _StarBatchNorm(nn.BatchNorm2d):
    """Keep PyTorch defaults (eps=1e-5, momentum=0.1) through the detector's exact-type BN initialization."""


class _StarConvBN(Conv):
    """Reuse Conv.forward and Conv.forward_fuse with StarNet's biased convolution and no implicit activation."""

    def __init__(self, c1, c2, kernel=1, stride=1, groups=1):
        # Construct the biased convolution once, preserving the upstream RNG sequence.
        nn.Module.__init__(self)
        self.conv = nn.Conv2d(c1, c2, kernel, stride, kernel // 2, groups=groups, bias=True)
        self.bn = _StarBatchNorm(c2)
        self.act = nn.Identity()


class StarNetStem(_StarConvBN):
    """Stride-two RGB stem with ReLU6."""

    def __init__(self, c1, c2):
        super().__init__(c1, c2, 3, 2)
        self.act = nn.ReLU6()


class StarBlock(nn.Module):
    """S050 residual block with a 3x channel expansion and zero drop-path rate."""

    def __init__(self, channels):
        super().__init__()
        hidden = 3 * channels
        self.dwconv = _StarConvBN(channels, channels, 7, groups=channels)
        self.f1 = nn.Conv2d(channels, hidden, 1)
        self.f2 = nn.Conv2d(channels, hidden, 1)
        self.g = _StarConvBN(hidden, channels)
        self.dwconv2 = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.act = nn.ReLU6()
        self.drop_path = nn.Identity()

    def forward(self, x):
        features = self.dwconv(x)
        product = self.act(self.f1(features)) * self.f2(features)
        return x + self.drop_path(self.dwconv2(self.g(product)))


class StarNetStage(nn.Module):
    """Downsample once, then return the final block output for feature reuse."""

    def __init__(self, c1, c2, depth):
        super().__init__()
        self.downsample = _StarConvBN(c1, c2, 3, 2)
        self.blocks = nn.Sequential(*(StarBlock(c2) for _ in range(depth)))

    def forward(self, x):
        return self.blocks(self.downsample(x))
