import torch

from bonito.nn import Convolution, Module, Serial, LinearCRFEncoder


def build(width, depth, activation="swish"):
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

    return Serial(
        [
            conv(1, 4, 5),
            conv(4, width, 5),
            LinearCRFEncoder(width, n_base, state_len),
        ]
    )
