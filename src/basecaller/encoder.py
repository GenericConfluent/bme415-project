# CITE: AI filled
"""Conv encoder whose size is set by a parameter budget and a per-layer distribution.

A *distribution* is a vector with one entry per conv layer. Entry ``i`` is the
share of the conv parameter budget that layer ``i`` should get. A conv layer
has about ``k * c_in * c_out`` parameters. So for a smooth width profile the
parameters of layer ``i`` grow roughly like ``width_i ** 2``. We therefore set
``width_i = alpha * sqrt(d_i)`` and bisect on the single scale ``alpha`` until
the conv stack hits the budget. (Solving ``k * c_{i-1} * c_i = p_i`` exactly,
one layer at a time, makes the widths swing wildly between large and tiny, so
we don't do that.)

The CRF head (``LinearCRFEncoder``) has a fixed output size of
``(n_base + 1) * n_base**state_len``. It is *not* part of the budget because its
size depends only on the last width. It is counted in every params and FLOPs
report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from bonito.nn import Convolution, LinearCRFEncoder, Permute, Serial

N_BASE = 4


# --------------------------------------------------------------------------
# Distributions over layers
# --------------------------------------------------------------------------

def normal_distribution(n_layers: int, mu: float = 0.5, sigma: float = 0.25) -> np.ndarray:
    """Gaussian bump over the layer index (normalised to [0, 1])."""
    x = np.linspace(0.0, 1.0, n_layers)
    d = np.exp(-((x - mu) ** 2) / (2 * sigma**2))
    return d / d.sum()


def linear_distribution(n_layers: int, slope: float) -> np.ndarray:
    """Linear ramp over the layer index; ``slope`` > 0 gives more params to later layers.

    Layer positions are mapped to x in [-1/2, 1/2] and weighted ``d(x) = 1 + slope * x``.
    So the last/first layer ratio is ``(2 + slope) / (2 - slope)`` (19x for 1.8).
    ``slope`` must be in (-2, 2) so every layer keeps a positive share.
    """
    if not -2.0 < slope < 2.0:
        raise ValueError("slope must be in (-2, 2) so every layer gets a positive share")
    x = np.linspace(-0.5, 0.5, n_layers)
    d = 1.0 + slope * x
    return d / d.sum()


def exp_distribution(n_layers: int, ratio: float = 19.0) -> np.ndarray:
    """Exponential decay ``d(x) = exp(-x)`` over the layer index, x in [0, ln(ratio)].

    The first layer gets ``ratio`` times the last layer's share. With the default 19
    this has the same end-to-end ratio as ``linear_neg`` (slope -1.8), so the two
    differ only in shape: exponential decay front-loads more of the budget.
    """
    x = np.linspace(0.0, np.log(ratio), n_layers)
    d = np.exp(-x)
    return d / d.sum()


DISTRIBUTIONS = {
    "normal": lambda n: normal_distribution(n),
    "linear_pos": lambda n: linear_distribution(n, slope=1.8),
    "linear_neg": lambda n: linear_distribution(n, slope=-1.8),
    "uniform": lambda n: np.full(n, 1.0 / n),
    # linear_neg taper on layers 1..n-1 with the last layer held at FIXED_LAST width.
    # The last width sets the size of the dense CRF head, and one step in it is a
    # large jump in params and accuracy; fixing it lets the budget move in small
    # steps through the earlier layers instead.
    "linear_neg_last8": lambda n: linear_distribution(n, slope=-1.8)[:-1],
    "linear_neg_last5": lambda n: linear_distribution(n, slope=-1.8)[:-1],
    # Same taper with a 3-wide head input: the low-accuracy targets (87%, 82%). With a
    # 5-wide head even tiny conv stacks stay near 89%, so those targets need a smaller head.
    "linear_neg_last3": lambda n: linear_distribution(n, slope=-1.8)[:-1],
    # 4-wide head input for the 87% target: a 3-wide head plateaus near 85% at 350+ bps.
    "linear_neg_last4": lambda n: linear_distribution(n, slope=-1.8)[:-1],
    # exp_distribution on layers 1..n-1 (same 19:1 range as linear_neg), last width fixed.
    "exp_neg_last5": lambda n: exp_distribution(n)[:-1],
}

# Distributions whose last conv layer has a fixed width. Their vector covers only
# the layers before it (length n_layers - 1).
FIXED_LAST = {"linear_neg_last8": 8, "linear_neg_last5": 5, "linear_neg_last3": 3, "linear_neg_last4": 4,
              "exp_neg_last5": 5}


def get_distribution(name: str, n_layers: int) -> np.ndarray:
    return DISTRIBUTIONS[name](n_layers)


def fixed_last_width(name: str) -> int | None:
    return FIXED_LAST.get(name)


# --------------------------------------------------------------------------
# Architecture
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class EncoderSpec:
    widths: tuple[int, ...]  # output channels of each conv layer
    kernel_sizes: tuple[int, ...]
    strides: tuple[int, ...]
    state_len: int = 5
    insize: int = 1
    activation: str = "swish"
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def n_score(self) -> int:
        return (N_BASE + 1) * N_BASE**self.state_len

    @property
    def stride(self) -> int:
        return int(np.prod(self.strides))

    def conv_params(self) -> int:
        return _conv_params(self.insize, self.widths, self.kernel_sizes)

    def head_params(self) -> int:
        return self.widths[-1] * self.n_score + self.n_score

    def params(self) -> int:
        return self.conv_params() + self.head_params()

    def flops_per_sample(self) -> float:
        """Forward FLOPs per input signal sample (multiply-add = 2 FLOPs).

        Conv layer: 2*k*c_in*c_out MACs+bias per output frame; the head: 2*w*n_score
        per frame. Element-wise activations are ignored. They are O(width)
        per frame, far below the matmuls.
        """
        flops = 0.0
        c_in, cum_stride = self.insize, 1
        for c_out, k, s in zip(self.widths, self.kernel_sizes, self.strides):
            cum_stride *= s
            flops += (2 * k * c_in * c_out + c_out) / cum_stride
            c_in = c_out
        flops += (2 * c_in * self.n_score + self.n_score) / cum_stride
        return flops

    def flops_per_base(self, samples_per_base: float) -> float:
        return self.flops_per_sample() * samples_per_base


def _conv_params(insize, widths, kernel_sizes) -> int:
    total, c_in = 0, insize
    for c_out, k in zip(widths, kernel_sizes):
        total += k * c_in * c_out + c_out
        c_in = c_out
    return total


def default_layout(n_layers: int, stride: int = 5, kernel: int = 9, stride_layer: int = 1):
    """Kernel sizes / strides: one strided (downsampling) layer, bonito-style."""
    ks = [kernel] * n_layers
    ss = [1] * n_layers
    ss[stride_layer] = stride
    ks[stride_layer] = max(kernel, 2 * stride + 1)  # cover at least two stride windows
    return tuple(ks), tuple(ss)


def spec_for_budget(
    param_budget: float,
    distribution: np.ndarray,
    *,
    state_len: int = 5,
    stride: int = 5,
    kernel: int = 9,
    stride_layer: int = 1,
    min_width: int = 2,
    fixed_last: int | None = None,
) -> EncoderSpec:
    """Choose conv widths so the conv stack uses ~``param_budget`` params, shaped by ``distribution``.

    With ``fixed_last``, the stack gets one more layer than ``distribution`` has
    entries: ``distribution`` shapes the layers before it, and the last layer is held
    at ``fixed_last`` channels. Its params still count towards the budget.
    """
    d = np.asarray(distribution, dtype=float)
    if d.ndim != 1 or len(d) < 2 or np.any(d <= 0):
        raise ValueError("distribution must be a 1-D vector of >=2 positive entries")
    d = d / d.sum()
    n_layers = len(d) + (fixed_last is not None)
    ks, ss = default_layout(n_layers, stride=stride, kernel=kernel, stride_layer=stride_layer)
    shape = np.sqrt(d)

    def widths(alpha):
        if fixed_last is not None:
            return tuple(max(min_width, int(round(alpha * s))) for s in shape) + (fixed_last,)
        return tuple(max(min_width, int(round(alpha * s))) for s in shape)

    lo, hi = 0.0, 1.0
    while _conv_params(1, widths(hi), ks) < param_budget:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if _conv_params(1, widths(mid), ks) < param_budget:
            lo = mid
        else:
            hi = mid
    # pick whichever rounding lands closer to the budget
    w = min((widths(lo), widths(hi)), key=lambda w: abs(_conv_params(1, w, ks) - param_budget))
    return EncoderSpec(
        widths=w, kernel_sizes=ks, strides=ss, state_len=state_len,
        meta={"param_budget": float(param_budget), "distribution": d.tolist(),
              "fixed_last": fixed_last},
    )


def build(spec: EncoderSpec) -> Serial:
    layers = []
    c_in = spec.insize
    for c_out, k, s in zip(spec.widths, spec.kernel_sizes, spec.strides):
        layers.append(Convolution(c_in, c_out, k, stride=s, padding=k // 2, bias=True,
                                  activation=spec.activation))
        c_in = c_out
    # conv output is (N, C, T); the CRF head wants (T, N, C)
    layers.append(Permute([2, 0, 1]))
    layers.append(LinearCRFEncoder(c_in, N_BASE, spec.state_len, activation="tanh", scale=5.0))
    return Serial(layers)


def encoder_for_budget(param_budget, distribution, **kwargs) -> tuple[Serial, EncoderSpec]:
    """
    param_budget: number of parameters allocated across the conv layers
    distribution: per-layer share of that budget (normalised internally)
    """
    spec = spec_for_budget(param_budget, distribution, **kwargs)
    return build(spec), spec


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def count_flops(module: torch.nn.Module, n_samples: int = 4000) -> float:
    """Measured forward FLOPs per input sample (Conv1d + Linear, 2 per MAC + bias).

    This runs a dummy forward pass with hooks, so it also works for modules
    that ``EncoderSpec.flops_per_sample`` doesn't describe.
    """
    total = 0.0

    def conv_hook(m: torch.nn.Conv1d, inp, out):
        nonlocal total
        n, c_out, t = out.shape
        macs = c_out * t * (m.in_channels // m.groups) * m.kernel_size[0]
        total += n * (2 * macs + (c_out * t if m.bias is not None else 0))

    def linear_hook(m: torch.nn.Linear, inp, out):
        nonlocal total
        rows = out.numel() // m.out_features
        total += rows * (2 * m.in_features * m.out_features + (m.out_features if m.bias is not None else 0))

    hooks = []
    for m in module.modules():
        if isinstance(m, torch.nn.Conv1d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    p = next(module.parameters())
    try:
        with torch.no_grad():
            module(torch.zeros(1, 1, n_samples, device=p.device, dtype=p.dtype))
    finally:
        for h in hooks:
            h.remove()
    return total / n_samples
