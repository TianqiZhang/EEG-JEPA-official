"""Public EEG-JEPA model API."""

from models.eeg_jepa import (
    DepthSpecificLatentPredictor,
    EEGJEPA,
    EEGJEPAEncoder,
    HierarchicalTargetFusion,
    compute_structured_latent_loss,
    compute_vcreg,
)

__all__ = [
    "EEGJEPA",
    "EEGJEPAEncoder",
    "HierarchicalTargetFusion",
    "DepthSpecificLatentPredictor",
    "compute_structured_latent_loss",
    "compute_vcreg",
]
