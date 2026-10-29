from bonito.crf.model import SeqdistModel, CTC_CRF
from bonito.nn import LinearCRFEncoder

# NOTE: This is not the encoder -> transformer -> decoder rough idea talked
# about before. I need to read more up on the SeqdistModel but it seems to use
# Viterbi internally to find the most likely path of a walk through a whole
# bunch of states?
#
# And from my current understanding the NN piece of the model is used to
# compute transition probabilities per window to figure out what the most
# likely next state (emitted base) is.
#
# This may give us a stronger tie to module 4 (more course relatedness).
def model(config):
    seqdist = CTC_CRF(state_len=5, alphabet=["N", "A", "C", "G", "T"])
    # TODO: Need to build an encoder here according to parameter count.
    # FIXME : (
    encoder = None
    # NOTE: May not be able to build off SeqdistModel (insufficient generality)
    model = SeqdistModel(encoder, seqdist)
    model.config = config
    return model
