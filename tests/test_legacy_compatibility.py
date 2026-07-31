from masks.eeg_block_mask import EEGBlockMaskCollator
from masks.nmet import NMETTargetSupportCollator
from models.cbramod_jepa21 import CBraModJEPA21, compute_dense_loss
from models.eeg_jepa import EEGJEPA, compute_structured_latent_loss


def test_legacy_public_aliases_resolve_to_canonical_objects():
    assert EEGBlockMaskCollator is NMETTargetSupportCollator
    assert CBraModJEPA21 is EEGJEPA
    assert compute_dense_loss is compute_structured_latent_loss
