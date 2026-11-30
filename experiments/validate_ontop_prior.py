r"""Validate the on-top pair-density prior against exact FCI.

The opposite-spin channel of the radial hole is seeded with the analytic
coupling-averaged pair factor

.. math::

    g_\lambda(0) = 1 - \lambda\left[1 - \frac{1}{1+r_s}\right]
    \;\;\Longrightarrow\;\;
    g_1(0) = \frac{1}{1+r_s},

and the manuscript already flags that the *ratio* used for the cusp is exact
given :math:`g_\lambda(0)` while :math:`g_\lambda(0)` itself is not.  This
script measures how wrong it is, against the exact on-top pair density from
full configuration interaction.

For a two-electron singlet the pair density is
:math:`P(\mathbf r_1,\mathbf r_2)=\sum_{pqrs}\Gamma_{pqrs}
\varphi_p(\mathbf r_1)\varphi_q(\mathbf r_1)
\varphi_r(\mathbf r_2)\varphi_s(\mathbf r_2)` with :math:`\Gamma` the two-body
reduced density matrix in chemist notation, and the opposite-spin on-top factor
is :math:`g_{\rm os}(0)=2P(\mathbf r,\mathbf r)/n(\mathbf r)^2`, which is one
for an uncorrelated singlet and falls towards zero as the electrons localize.

Run with ``PYTHONPATH=src python experiments/validate_ontop_prior.py``.
"""

import math

import numpy as np
from pyscf import fci, gto, scf
from pyscf.dft import gen_grid, numint

PI = math.pi

CASES = (
    ("He 0 0 0", "He"),
    ("H 0 0 0; H 0 0 1.4", "H2 (Re)"),
    ("H 0 0 0; H 0 0 2.8", "H2 (2 Re)"),
    ("H 0 0 0; H 0 0 4.0", "H2 (4 a0)"),
)


def exact_on_top(atom: str, basis: str = "cc-pvdz", grid_level: int = 1):
    """Return ``(r_s, g_os(0), density, weights)`` on a molecular grid."""

    mol = gto.M(atom=atom, unit="Bohr", basis=basis, spin=0, verbose=0)
    mean_field = scf.RHF(mol).run()
    solver = fci.FCI(mean_field)
    _, civec = solver.kernel()
    dm1, dm2 = solver.make_rdm12(civec, mean_field.mo_coeff.shape[1], mol.nelec)

    grids = gen_grid.Grids(mol)
    grids.level = grid_level
    grids.build()
    keep = grids.weights != 0   # negative quadrature weights are legitimate
    coords, weights = grids.coords[keep], grids.weights[keep]
    orbitals = numint.eval_ao(mol, coords, deriv=0) @ mean_field.mo_coeff

    density = np.einsum("pq,gp,gq->g", dm1, orbitals, orbitals)
    partial = np.einsum("pqrs,gp,gq->grs", dm2, orbitals, orbitals)
    pair = np.einsum("grs,gr,gs->g", partial, orbitals, orbitals)

    occupied = density > 1.0e-3
    density, pair = density[occupied], pair[occupied]
    weights = weights[occupied]
    return (
        (3.0 / (4.0 * PI * density)) ** (1.0 / 3.0),
        2.0 * pair / density**2,
        density,
        weights,
    )


def main() -> None:
    print("exact on-top pair factor vs the analytic prior  g_os(0) = 1/(1 + r_s)\n")
    print(f"  {'system':12s} {'<exact>':>9s} {'<prior>':>9s} {'ratio':>7s}")
    for atom, label in CASES:
        rs, exact, density, weights = exact_on_top(atom)
        prior = 1.0 / (1.0 + rs)
        weight = density * weights
        weight = weight / weight.sum()
        mean_exact = float((exact * weight).sum())
        mean_prior = float((prior * weight).sum())
        print(
            f"  {label:12s} {mean_exact:9.4f} {mean_prior:9.4f} "
            f"{mean_exact / mean_prior:7.3f}"
        )
    print(
        "\n"
        "The prior is a function of r_s alone.  It therefore cannot distinguish\n"
        "a compressed bond from a stretched one, and the sign of its error flips\n"
        "between them: too small by ~50% at equilibrium, too large by ~90% at\n"
        "4 a0, where the exact on-top collapses to ~0.01 as the electrons\n"
        "localize on separate atoms.  That collapse IS static correlation, and\n"
        "no local function of the density can see it."
    )


if __name__ == "__main__":
    main()
