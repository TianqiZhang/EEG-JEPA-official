"""Compatibility imports for the historical mask-collator module.

New code should import :class:`NMETTargetSupportCollator` from
``masks.nmet``.
"""

from masks.nmet import EEGBlockMaskCollator, NMETTargetSupportCollator

__all__ = ["NMETTargetSupportCollator", "EEGBlockMaskCollator"]
