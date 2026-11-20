from bonito.crf.model import CTC_CRF, SeqdistModel

from basecaller.encoder import EncoderSpec, build, spec_for_budget

ALPHABET = ["N", "A", "C", "G", "T"]


# NOTE: SeqdistModel works as-is: it takes any encoder that maps a
# (N, 1, T_signal) signal to (T_frames, N, n_score) CRF scores. Inside, the
# CTC-CRF runs Viterbi/forward-backward over k-mer states (state_len bases).
# The NN only gives per-frame transition scores.
def model(spec: EncoderSpec, config: dict | None = None) -> SeqdistModel:
    seqdist = CTC_CRF(state_len=spec.state_len, alphabet=ALPHABET)
    encoder = build(spec)
    m = SeqdistModel(encoder, seqdist)
    m.config = config or {}
    m.spec = spec
    return m


def model_for_budget(param_budget, distribution, config=None, **kwargs) -> SeqdistModel:
    return model(spec_for_budget(param_budget, distribution, **kwargs), config)
