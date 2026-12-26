"""Independent B6 attention checks. Only use isolated models, never the training instance."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from lcbr_b6_init import require


def reference_index(step):
    """Use explicit pairs of coordinates instead of linear token arithmetic."""
    queries = torch.cartesian_prod(torch.arange(20), torch.arange(20)) * step
    keys = torch.cartesian_prod(torch.arange(20 * step), torch.arange(20 * step))
    delta = (queries[:, None] - keys).abs()
    return delta @ torch.tensor([20 * step, 1])


def reference(layer, x, kind, index):
    """Independent channel-last head layout and einsums. BN uses the same evaluation statistics."""
    down = kind == "transition"
    if kind == "stage3":
        z = layer.stride_conv(x)
    else:
        z = x
    if down:
        q = layer.q.proj(layer.q.local(z) + z[:, :, ::2, ::2])
    else:
        q = layer.q(z)
    k, v = layer.k(z), layer.v(z)
    qhw = q.shape[-2:]
    b = x.shape[0]

    def rearrange(tensor, head_dim):
        return tensor.permute(0, 2, 3, 1).reshape(b, -1, 8, head_dim)

    d = 16 if down else 32
    scores = torch.einsum("bihd,bjhd->bhij", rearrange(q, d), rearrange(k, d)) / d**0.5
    table = F.embedding(index, layer.attention_biases.T).permute(2, 0, 1)[None]
    bias = F.interpolate(table, size=scores.shape[-2:], mode="bicubic", align_corners=False)
    scores = scores + bias
    if down:
        weights = torch.softmax(scores, dim=3)
    else:
        def mix(conv, data):
            return torch.einsum("oi,bijl->bojl", conv.weight[:, :, 0, 0], data) + conv.bias[None, :, None, None]

        weights = mix(layer.talking_head2, torch.softmax(mix(layer.talking_head1, scores), dim=3))
    values = torch.einsum("bhij,bjhd->bihd", weights, rearrange(v, 4 * d))
    local = layer.v_local(v)
    y = values.reshape(b, *qhw, 32 * d).permute(0, 3, 1, 2) + local
    if kind == "stage3":
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return layer.proj[1](F.gelu(y))


def check_attention(model):
    """Amplify both residuals and use nonuniform bias to expose incorrect ordering or stale values."""
    net = model.model[0].network
    rng = torch.Generator().manual_seed(42)
    result = {}
    atol, rtol = 2e-9, 2e-7
    for kind, source, channels in (("stage3", net[4][4], 72), ("transition", net[5], 72), ("stage4", net[6][2], 136)):
        unit = deepcopy(source).cpu().double().eval()
        down = kind == "transition"
        attn = unit.attn if down else unit.token_mixer
        idx = reference_index(2 if down else 1)
        require(torch.equal(idx, attn.attention_bias_idxs), f"{kind} offset index mismatch")
        with torch.no_grad():
            attn.attention_biases.normal_(0.1, 0.45, generator=rng)
            if not down:
                unit.layer_scale_1.fill_(0.75)
                unit.layer_scale_2.fill_(0.5)
        # Compare the actual mixer directly at the full, unresized base grid.
        side = 20 if kind == "stage4" else 40
        with torch.no_grad():
            base = torch.randn(1, channels, side, side, generator=rng, dtype=torch.double)
            a, b = attn(base), reference(attn, base, kind, idx)
            torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
            base_error = (a - b).abs().max().item()

        # A batch of two asymmetric odd grids exercises bias broadcasting and nontrivial bicubic resizing.
        x = torch.randn(2, channels, 13, 11, generator=rng, dtype=torch.double, requires_grad=True)
        actual = unit(x)
        ref = reference(attn, x, kind, idx)
        if down:
            ref = ref + unit.conv(x)
        else:
            ref = x + unit.layer_scale_1 * ref
            ref = ref + unit.layer_scale_2 * unit.mlp(ref)
        torch.testing.assert_close(actual, ref, atol=atol, rtol=rtol)
        grad = torch.randn(ref.shape, generator=rng, dtype=torch.double)
        params = {"input": x, **dict(unit.named_parameters())}
        gradients = torch.autograd.grad(actual, tuple(params.values()), grad)
        expected = torch.autograd.grad(ref, tuple(params.values()), grad)
        errors = {}
        for name, left, right in zip(params, gradients, expected):
            torch.testing.assert_close(left, right, atol=atol, rtol=rtol, msg=lambda s: f"{kind}.{name} {s}")
            errors[name] = (left - right).abs().max().item()
            if name.endswith("attention_biases"):
                require(right.abs().max() > 0, "Relative bias disconnected")
        result[kind] = dict(index_shape=list(idx.shape), index_exact=True, base_max=base_error,
                            odd_max=(actual - ref).detach().abs().max().item(), gradient_max=max(errors.values()),
                            gradient_tensors=len(errors), atol=atol, rtol=rtol, dtype="float64")
    return result


@torch.no_grad()
def measure_macs(model, image):
    """Trace actual @ operands separately from Conv2d, including the two talking heads per mixer."""
    import thop

    backbone = model.model[0]
    conv, products = {}, []

    def record(name, module, out):
        conv[name] = out.numel() * module.weight[0].numel()

    class Products(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func.__name__ in ("matmul", "__matmul__"):
                left, right = args
                products.append(dict(left=list(left.shape), right=list(right.shape), macs=out.numel() * left.size(-1)))
            return out

    handles = [m.register_forward_hook(lambda m, args, out, key=k: record(key, m, out))
               for k, m in backbone.named_modules() if isinstance(m, nn.Conv2d)]
    try:
        with Products():
            backbone(image)
    finally:
        for handle in handles:
            handle.remove()
    conv_total = sum(conv.values())
    mm_total = sum(p["macs"] for p in products)
    talking = sum(v for k, v in conv.items() if "talking_head" in k)
    require(len(conv) == 83 and conv_total == 2_085_622_400 and talking == 81_920_000, "Conv MACs changed")
    require(len(products) == 10 and mm_total == 1_228_800_000, "Attention MACs changed")
    thop_total = thop.profile(backbone, inputs=(image,), verbose=False)[0]
    # The only additional counted backbone operation in THOP 2.1.6 is LGQuery pooling.
    require(conv_total <= thop_total < conv_total + min(p["macs"] for p in products),
            f"Recheck THOP matmul coverage before supplementing: {thop_total}")
    return dict(conv_macs=conv_total, talking_head_included=talking, products=products, qk_av_macs=mm_total,
                backbone_thop_macs=thop_total, thop_counts_qk_av=False, additional_gflops=2 * mm_total / 1e9)
