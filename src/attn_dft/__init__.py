"""Attention-based exchange-correlation functional research core."""

from .attention import (
    AtomCenteredFactorizedAttentionBlock,
    DenseDistanceWeightedSelfAttention,
    NonlocalIntegralAttention,
)
from .constants import HARTREE_TO_KCAL_PER_MOL
from .dispersion import LearnedDampedDispersion
from .energy import (
    B3LYPCoefficients,
    XCResult,
    constrained_enhancement_energy_density,
    integrate_xc_energy,
    lda_correlation_per_particle_pz81,
    lda_exchange_per_particle,
    paper2025_postprocess,
    spin_lda_xc_energy_density,
    spin_lda_exchange_energy_density,
)
from .features import (
    DensityFeatures,
    preprocess_constrained_enhancement_features,
    preprocess_2025_features,
    preprocess_2026_correlation_features,
    preprocess_2026_exchange_features,
)
from .losses import reaction_energy_loss, skala_weighted_reaction_energy_loss
from .model import (
    ACHAFunctionalCore,
    ACHAXCHoleFunctionalCore,
    ConstrainedAttentionFunctionalCore,
    Paper2025ADFunctionalCore,
    Paper2026B3LYPAttFFunctionalCore,
)
from .pair_density import (
    SpinPairDensityResult,
    SpinResolvedPairDensityTransport,
    block_marginal_error,
    hole_charge,
    total_hole_charge,
)
from .skala_data import (
    TAE25Molecule,
    atom_record_id,
    atomization_reaction,
    iter_tae25_records,
    molecule_record_id,
    read_tae25_index,
    write_atomization_reactions,
    write_tae25_index,
)
from .training import (
    ReactionMetrics,
    evaluate_reactions,
    metrics_from_predictions,
    molecule_total_energy,
    reaction_batch_predictions,
    reaction_loss_from_predictions,
    reaction_prediction,
    split_reactions,
    train_reaction_epoch,
    validate_reaction_dataset,
)
from .vxc import GridFunctionalDerivatives, grid_functional_derivatives
from .xc_hole import HoleResidualResult, NormalizedResidualHoleAttention, weighted_normalize_rows

__all__ = [
    "ACHAFunctionalCore",
    "ACHAXCHoleFunctionalCore",
    "AtomCenteredFactorizedAttentionBlock",
    "B3LYPCoefficients",
    "ConstrainedAttentionFunctionalCore",
    "DenseDistanceWeightedSelfAttention",
    "DensityFeatures",
    "GridFunctionalDerivatives",
    "HARTREE_TO_KCAL_PER_MOL",
    "HoleResidualResult",
    "LearnedDampedDispersion",
    "NonlocalIntegralAttention",
    "NormalizedResidualHoleAttention",
    "Paper2025ADFunctionalCore",
    "Paper2026B3LYPAttFFunctionalCore",
    "ReactionMetrics",
    "SpinPairDensityResult",
    "SpinResolvedPairDensityTransport",
    "TAE25Molecule",
    "XCResult",
    "atom_record_id",
    "atomization_reaction",
    "block_marginal_error",
    "constrained_enhancement_energy_density",
    "evaluate_reactions",
    "grid_functional_derivatives",
    "integrate_xc_energy",
    "iter_tae25_records",
    "hole_charge",
    "lda_correlation_per_particle_pz81",
    "lda_exchange_per_particle",
    "metrics_from_predictions",
    "molecule_record_id",
    "molecule_total_energy",
    "paper2025_postprocess",
    "preprocess_constrained_enhancement_features",
    "preprocess_2025_features",
    "preprocess_2026_correlation_features",
    "preprocess_2026_exchange_features",
    "reaction_batch_predictions",
    "reaction_energy_loss",
    "reaction_loss_from_predictions",
    "reaction_prediction",
    "read_tae25_index",
    "skala_weighted_reaction_energy_loss",
    "split_reactions",
    "spin_lda_xc_energy_density",
    "spin_lda_exchange_energy_density",
    "total_hole_charge",
    "train_reaction_epoch",
    "validate_reaction_dataset",
    "weighted_normalize_rows",
    "write_atomization_reactions",
    "write_tae25_index",
]
