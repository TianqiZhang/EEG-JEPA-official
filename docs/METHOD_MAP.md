# Paper-to-code method map

| Paper term | Canonical code |
|---|---|
| Structured Latent Prediction | `models.eeg_jepa.EEGJEPA` |
| Target Content: EMA Contextual States | `EEGJEPA.target_encoder` and `update_target_encoder` |
| Target Support: N-MET | `masks.nmet.NMETTargetSupportCollator` |
| Target Depth: Hierarchical Supervision | `target_depths=(3, 6, 9)` plus `final` |
| Hierarchical target fusion | `HierarchicalTargetFusion` |
| Depth-specific latent predictor | `DepthSpecificLatentPredictor` |
| Context Consistency | `context_consistency_weight` |
| VCReg | `compute_vcreg` |

N-MET denotes **Neurotopology-Aware Multi-scale Electrode-Temporal Masking**.
Depths exposed to users are one-based. Internally, the encoder still stores
zero-based indices because that convention is required to load the research
checkpoints without changing their state dictionaries.

Historical imports and argument names remain as compatibility aliases. They
are not used by the paper-facing launch scripts.
