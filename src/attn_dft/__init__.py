"""ACHA-XC: a constraint-exact local radial exchange-correlation hole.

The learned object is the coupling-constant-averaged XC hole in relative
coordinates, ``h(r, u)``, expanded in a fixed unit-charge radial basis with
attention-driven per-point coefficients.  Every exact condition -- hole charge,
same-spin Pauli on-top, coupling-averaged cusp -- is a pointwise linear
constraint imposed by closed-form projection, and the ``u`` integral is
analytic.
"""

from .attention import AtomCenteredFactorizedAttentionBlock, ResidualMLP
from .constants import HARTREE_TO_KCAL_PER_MOL
from .dispersion import LearnedDampedDispersion
from .energy import (
    VACUUM_DENSITY_FLOOR,
    XCResult,
    lda_correlation_per_particle_pz81,
    screened_power,
    spin_lda_exchange_energy_density,
    spin_lda_xc_energy_density,
)
from .losses import reaction_energy_loss, skala_weighted_reaction_energy_loss
from .model import ACHARadialHoleFunctional
from .pyscf_interface import (
    assemble_gks_xc_matrix,
    assemble_spin_gks_xc_matrices,
    evaluate_acha_xc_on_pyscf_grid,
    make_acha_uks,
    pyscf_mgga_grid_inputs,
)
from .radial_hole import (
    LIEB_OXFORD_FACTOR,
    LocalRadialHoleTransport,
    RadialHoleBasis,
    RadialHoleResult,
    bounded_correlation_features,
    bounded_scaling_features,
    coupling_averaged_cusp_ratio,
    fermi_hole_shape_factor,
    gauss_legendre_coupling_constants,
    inhomogeneity_gate,
    make_radial_hole_basis,
    project_onto_affine_constraints,
    project_onto_constraint_null_space,
    semilocal_invariants,
    smooth_lieb_oxford_bound,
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
from .stages import (
    AnalyticConditionCase,
    SelfConsistentTargets,
    exact_condition_loss,
    hydrogenic_one_electron_density,
    make_analytic_condition_cases,
    self_consistent_supervision_loss,
    self_consistent_target_from_record,
    size_consistency_error,
    train_exact_condition_epoch,
    uniform_gas_cell,
    verify_exact_conditions,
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

__all__ = [
    "ACHARadialHoleFunctional",
    "AnalyticConditionCase",
    "AtomCenteredFactorizedAttentionBlock",
    "GridFunctionalDerivatives",
    "HARTREE_TO_KCAL_PER_MOL",
    "LIEB_OXFORD_FACTOR",
    "LearnedDampedDispersion",
    "LocalRadialHoleTransport",
    "RadialHoleBasis",
    "RadialHoleResult",
    "ReactionMetrics",
    "ResidualMLP",
    "SelfConsistentTargets",
    "TAE25Molecule",
    "VACUUM_DENSITY_FLOOR",
    "XCResult",
    "assemble_gks_xc_matrix",
    "assemble_spin_gks_xc_matrices",
    "atom_record_id",
    "atomization_reaction",
    "bounded_correlation_features",
    "bounded_scaling_features",
    "coupling_averaged_cusp_ratio",
    "evaluate_acha_xc_on_pyscf_grid",
    "evaluate_reactions",
    "exact_condition_loss",
    "fermi_hole_shape_factor",
    "gauss_legendre_coupling_constants",
    "grid_functional_derivatives",
    "hydrogenic_one_electron_density",
    "inhomogeneity_gate",
    "iter_tae25_records",
    "lda_correlation_per_particle_pz81",
    "make_acha_uks",
    "make_analytic_condition_cases",
    "make_radial_hole_basis",
    "metrics_from_predictions",
    "molecule_record_id",
    "molecule_total_energy",
    "project_onto_affine_constraints",
    "project_onto_constraint_null_space",
    "pyscf_mgga_grid_inputs",
    "reaction_batch_predictions",
    "reaction_energy_loss",
    "reaction_loss_from_predictions",
    "reaction_prediction",
    "read_tae25_index",
    "screened_power",
    "self_consistent_supervision_loss",
    "self_consistent_target_from_record",
    "semilocal_invariants",
    "size_consistency_error",
    "skala_weighted_reaction_energy_loss",
    "smooth_lieb_oxford_bound",
    "spin_lda_exchange_energy_density",
    "spin_lda_xc_energy_density",
    "split_reactions",
    "train_exact_condition_epoch",
    "train_reaction_epoch",
    "uniform_gas_cell",
    "validate_reaction_dataset",
    "verify_exact_conditions",
    "write_atomization_reactions",
    "write_tae25_index",
]
