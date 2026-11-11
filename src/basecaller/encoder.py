import torch

from bonito.nn import Convolution, Module, Serial, LinearCRFEncoder

def build(layer_sizes, activation="swish"):
    def conv(dim_in, dim_out, ks, stride=1):
        return Convolution(
            dim_in,
            dim_out,
            ks,
            stride=stride,
            padding=ks // 2,
            bias=True,
            activation=activation,
        )

    layers = conv(dim_in, dim_out, 5) for dim_in, dim_out in zip(layer_sizes[:-1], layer_sizes[1:])
    layers.append(LinearCRFEncoder(width, n_base, state_len))

    return Serial(layers)

def count_flops(model):
    # FIXME: This only counts the number of parameters (need also their usage).
    total = sum(p.numel() for p in module.parameters())
    return total

def encoder_for_budget(param_budget, distribution: np.ndarray):
    """
    param_budget: number of parameters we allocate across the model
    distribution: describes the layers and what ratio of params to be allocated to particular layer
    """
    layer_sizes = param_budget * distribution
    return build(layer_sizes)

