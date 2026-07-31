"""Compatibility imports for checkpoints and scripts using historical names.

New code should import from :mod:`models.eeg_jepa`.
"""

from models.eeg_jepa import (  # noqa: F401
    CBraModEncoderMultiLevel,
    CBraModJEPA21,
    DepthSpecificLatentPredictor,
    EEGJEPA,
    EEGJEPAEncoder,
    EEGPredictorDenseMultiLevel,
    HierarchicalTargetFusion,
    MultiLevelFusion,
    compute_dense_loss,
    compute_min_distances,
    compute_structured_latent_loss,
    compute_vcreg,
    compute_vcr_regularization,
    indices_to_binary_mask,
)

__all__ = [
    "EEGJEPA",
    "EEGJEPAEncoder",
    "HierarchicalTargetFusion",
    "DepthSpecificLatentPredictor",
    "compute_structured_latent_loss",
    "compute_vcreg",
    "indices_to_binary_mask",
    "compute_min_distances",
    "CBraModJEPA21",
    "CBraModEncoderMultiLevel",
    "MultiLevelFusion",
    "EEGPredictorDenseMultiLevel",
    "compute_dense_loss",
    "compute_vcr_regularization",
]
