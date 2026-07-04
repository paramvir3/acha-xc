"""Training objectives for reaction-energy data."""

from __future__ import annotations

import torch


def reaction_energy_loss(
    species_total_energies: torch.Tensor,
    stoichiometric_matrix: torch.Tensor,
    reference_reaction_energies: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Least-squares reaction-energy objective from the papers.

    Args:
        species_total_energies: shape ``[S]``.
        stoichiometric_matrix: shape ``[R, S]`` with negative reactants and
            positive products.
        reference_reaction_energies: shape ``[R]``.
    """

    predicted = stoichiometric_matrix @ species_total_energies
    squared = (predicted - reference_reaction_energies).pow(2)
    if reduction == "mean":
        return squared.mean()
    if reduction == "sum":
        return squared.sum()
    if reduction == "none":
        return squared
    raise ValueError("reduction must be 'mean', 'sum', or 'none'")


def skala_weighted_reaction_energy_loss(
    species_total_energies: torch.Tensor,
    stoichiometric_matrix: torch.Tensor,
    reference_reaction_energies: torch.Tensor,
    energy_floor: float = 1.0e-4,
    reduction: str = "mean",
) -> torch.Tensor:
    """Skala-style weighted reaction-energy objective.

    The Skala supplement weights each squared reaction error by
    ``1 / (1e-4 Eh + |Delta E_ref|)``. Energies must be in Hartree.
    """

    predicted = stoichiometric_matrix @ species_total_energies
    weighted = (predicted - reference_reaction_energies).pow(2) / (
        energy_floor + reference_reaction_energies.abs()
    )
    if reduction == "mean":
        return weighted.mean()
    if reduction == "sum":
        return weighted.sum()
    if reduction == "none":
        return weighted
    raise ValueError("reduction must be 'mean', 'sum', or 'none'")
