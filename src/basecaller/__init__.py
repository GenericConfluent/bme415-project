from basecaller import crf_torch

crf_torch.install()  # before bonito.crf: works without koi, and off CUDA

from bonito.crf.model import CTC_CRF, SeqdistModel  # noqa: E402

from basecaller.encoder import EncoderSpec, build, spec_for_budget

ALPHABET = ["N", "A", "C", "G", "T"]


# Raw Labled Data (unrealistic):
# (currents: [1.2, 2.2, 2.2, 2.5, 2.5, 1.1, 2.5, 2.5, 1.1], truth: [A, T, T], alignment: )
# NOTE:
# - Above is shown a single datum from the dataset.
# - The full `currents` array is called a read.
# - `alignment` is needed because the DNA will not travel through the nanopore at
# constant speed. This happens empirically as suggested by "Inverted duplicate DNA sequences
# increase translocation rates through sequencing nanopores resulting in reduced base calling
# accuracy" (Spealman, Burrell, and Gresham). But more importantly our datasource, squigulator,
# does this: "Normal distributions are also used for generating noise along the time domain" (gamaarachchi2023squigulator),

# Pipeline:
# Windows (windows = currents.len() - window_size, window_size)
# ----> Encoder ---->
# State Lattice (windows, 5 * 4 ** history.len(),)
#    N   A   C   G  T
# A  +3  -1  +5
# T
# C
# G
# ----> CTC-CRF ---->
#
# NOTE:
# - The above model does not handle alignment (as in sequence alignment, not the alignment
# info we need n the raw data for training). A basecaller is only responsible for
# converting the current values into bases. We only basecall for a single read at a time.
# - The windows from the entire read are fed into the basecaller all at once, not once at a time.
#


def model(spec: EncoderSpec, config: dict | None = None) -> SeqdistModel:
    seqdist = CTC_CRF(state_len=spec.state_len, alphabet=ALPHABET)
    encoder = build(spec)
    m = SeqdistModel(encoder, seqdist)
    m.config = config or {}
    m.spec = spec
    return m


def model_for_budget(param_budget, distribution, config=None, **kwargs) -> SeqdistModel:
    return model(spec_for_budget(param_budget, distribution, **kwargs), config)
