r"""Closed-shell densities as weights on a fixed mesh of local descriptors.

Without spin polarization a meta-GGA reads three numbers at each point,
:math:`x=(r_s,s,\alpha)`.  Its difference from r2SCAN is therefore

.. math::

    e_{\rm xc}^\theta(\mathbf r)-e_{\rm xc}^{\rm r2SCAN}(\mathbf r)
        =n(\mathbf r)^{4/3}\,g_\theta\bigl(x(\mathbf r)\bigr),

and on a quadrature :math:`\{\mathbf r_i,w_i\}` the energy difference of a molecule
:math:`M` is

.. math::

    \delta E_M(\theta)=\sum_i w_i\,n_i^{4/3}\,g_\theta(x_i)
        \approx\sum_a W_{Ma}\,g_\theta(x_a),\qquad
    W_{Ma}=\sum_i w_i\,n_i^{4/3}\,L_a(x_i),

with :math:`L_a` local cubic Lagrange polynomials on a uniform mesh
:math:`\{x_a\}`.  :math:`W` does not depend on the parameters, so it is computed
once per density.  Afterwards a training step evaluates the network on the mesh
nodes alone, whatever the number of molecules, and a molecule needs tens of
kilobytes instead of the tens of megabytes of its grid.

The polynomials reproduce any cubic in the mesh coordinates, so
:math:`\sum_aW_{Ma}` is exactly :math:`\int n^{4/3}`, and the error for a smooth
:math:`g_\theta` falls as the fourth power of the spacing.

Open shells depend on seven variables and are not represented here; the few
atoms a training set needs are evaluated on their own grids.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import itertools

import torch

from .constants import PI

#: Nodes along :math:`\ln r_s`, :math:`s/(1+s)` and :math:`\alpha/(1+\alpha)`.
DEFAULT_SHAPE = (28, 32, 32)
#: From inside the core of argon (0.04 at the nucleus) to :math:`n=2.4\times10^{-7}`.
RS_RANGE = (0.03, 100.0)
#: Ends of the :math:`s/(1+s)` and :math:`\alpha/(1+\alpha)` axes: 32 and 99.
S_MAX, ALPHA_MAX = 32.0, 99.0
#: Points below this density carry no weight.
DENSITY_CUTOFF = 1.0e-12

_KF = (3.0 * PI**2) ** (1.0 / 3.0)
_TAU_UNIF = 0.3 * (3.0 * PI**2) ** (2.0 / 3.0)


class DescriptorMesh:
    r"""Uniform mesh in :math:`(\ln r_s,\ s/(1+s),\ \alpha/(1+\alpha))`.

    :meth:`deposit` turns a closed-shell density on a grid into node weights
    :math:`W_{Ma}`; :meth:`learned_enhancement` evaluates :math:`g_\theta` on the
    nodes.  Points outside the mesh are moved to its nearest face.
    """

    def __init__(
        self,
        shape: tuple[int, int, int] = DEFAULT_SHAPE,
        rs_range: tuple[float, float] = RS_RANGE,
        s_max: float = S_MAX,
        alpha_max: float = ALPHA_MAX,
    ) -> None:
        if min(shape) < 4:
            raise ValueError("cubic interpolation needs at least four nodes per axis")
        self.shape = tuple(int(n) for n in shape)
        lower = torch.tensor([rs_range[0], 0.0, 0.0], dtype=torch.float64)
        upper = torch.tensor([rs_range[1], s_max, alpha_max], dtype=torch.float64)
        self.lower = torch.stack((lower[0].log(), lower[1], lower[2]))
        self.upper = torch.stack(
            (upper[0].log(), upper[1] / (1.0 + upper[1]), upper[2] / (1.0 + upper[2]))
        )
        counts = torch.tensor(self.shape, dtype=torch.float64)
        self.spacing = (self.upper - self.lower) / (counts - 1.0)
        axes = [
            torch.linspace(float(self.lower[k]), float(self.upper[k]), self.shape[k], dtype=torch.float64)
            for k in range(3)
        ]
        log_rs, mapped_s, mapped_alpha = (
            axis.reshape(-1) for axis in torch.meshgrid(*axes, indexing="ij")
        )
        self.rs = log_rs.exp()
        self.s = mapped_s / (1.0 - mapped_s)
        self.alpha = mapped_alpha / (1.0 - mapped_alpha)
        self.density = 3.0 / (4.0 * PI * self.rs**3)

    @property
    def size(self) -> int:
        return self.shape[0] * self.shape[1] * self.shape[2]

    def settings(self) -> dict:
        """What a file of node weights must record to be read back."""

        return {
            "shape": list(self.shape),
            "rs_range": [float(self.lower[0].exp()), float(self.upper[0].exp())],
            "s_max": float(self.upper[1] / (1.0 - self.upper[1])),
            "alpha_max": float(self.upper[2] / (1.0 - self.upper[2])),
        }

    def coordinates(
        self, rho: torch.Tensor, grad_norm: torch.Tensor, tau: torch.Tensor
    ) -> torch.Tensor:
        r"""``[3, N]`` mesh coordinates of a positive density, :math:`|\nabla n|` and :math:`\tau`."""

        kf = _KF * rho.pow(1.0 / 3.0)
        s = grad_norm / (2.0 * kf * rho)
        weizsaecker = grad_norm.pow(2) / (8.0 * rho)
        alpha = (tau - weizsaecker).clamp(min=0.0) / (_TAU_UNIF * rho.pow(5.0 / 3.0))
        log_rs = (3.0 / (4.0 * PI * rho)).log() / 3.0
        return torch.stack((log_rs, s / (1.0 + s), alpha / (1.0 + alpha)))

    def deposit(
        self,
        quadrature_weights: torch.Tensor,
        rho: torch.Tensor,
        grad_norm: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        r"""Node weights :math:`W_a=\sum_iw_in_i^{4/3}L_a(x_i)` of a closed-shell density.

        All arguments are for the total density.  Weights of grid blocks add up,
        so a density may be deposited block by block.
        """

        keep = rho > DENSITY_CUTOFF
        rho = rho[keep].double()
        x = self.coordinates(rho, grad_norm[keep].double(), tau[keep].double())
        amount = quadrature_weights[keep].double() * rho.pow(4.0 / 3.0)
        first, basis = [], []
        for k, count in enumerate(self.shape):
            z = ((x[k] - self.lower[k]) / self.spacing[k]).clamp(0.0, count - 1.0)
            start = (z.floor().long() - 1).clamp(0, count - 4)
            t = z - start - 1.0
            first.append(start)
            basis.append(
                (
                    -t * (t - 1.0) * (t - 2.0) / 6.0,
                    (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
                    -(t + 1.0) * t * (t - 2.0) / 2.0,
                    (t + 1.0) * t * (t - 1.0) / 6.0,
                )
            )
        weights = torch.zeros(self.size, dtype=torch.float64)
        for a in range(4):
            for b in range(4):
                plane = ((first[0] + a) * self.shape[1] + first[1] + b) * self.shape[2] + first[2]
                partial = amount * basis[0][a] * basis[1][b]
                for c in range(4):
                    weights.index_add_(0, plane + c, partial * basis[2][c])
        return weights

    def _slopes(
        self, rho: torch.Tensor, grad_norm: torch.Tensor, tau: torch.Tensor
    ) -> Iterator[tuple[torch.Tensor, list[torch.Tensor]]]:
        r"""For each of the 64 nodes around a point, its index and three derivatives.

        They are those of :math:`n^{4/3}L_a(x)` with respect to :math:`n`,
        :math:`|\nabla n|` and :math:`\tau`.  All densities must be positive.
        """

        rho, grad_norm, tau = rho.double(), grad_norm.double(), tau.double()
        x = self.coordinates(rho, grad_norm, tau)
        kf_rho, uniform = _KF * rho.pow(4.0 / 3.0), _TAU_UNIF * rho.pow(5.0 / 3.0)
        weizsaecker = grad_norm.pow(2) / (8.0 * rho)
        above = (tau > weizsaecker).double()
        s, alpha = grad_norm / (2.0 * kf_rho), above * (tau - weizsaecker) / uniform
        ds, dalpha, none = (1.0 + s).pow(-2), (1.0 + alpha).pow(-2), torch.zeros_like(rho)
        # ``chain[k][j]``: derivative of mesh coordinate j by field k
        chain = (
            (-1.0 / (3.0 * rho), -4.0 / 3.0 * s / rho * ds,
             (above * weizsaecker / uniform - 5.0 / 3.0 * alpha) / rho * dalpha),
            (none, ds / (2.0 * kf_rho), -above * grad_norm / (4.0 * rho * uniform) * dalpha),
            (none, none, above / uniform * dalpha),
        )
        first, basis, slope = [], [], []
        for k, count in enumerate(self.shape):
            z = (x[k] - self.lower[k]) / self.spacing[k]
            inside = ((z > 0.0) & (z < count - 1.0)) / self.spacing[k]
            z = z.clamp(0.0, count - 1.0)
            start = (z.floor().long() - 1).clamp(0, count - 4)
            t = z - start - 1.0
            first.append(start)
            basis.append((-t * (t - 1.0) * (t - 2.0) / 6.0, (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
                          -(t + 1.0) * t * (t - 2.0) / 2.0, (t + 1.0) * t * (t - 1.0) / 6.0))
            slope.append([inside * d for d in (
                -(3.0 * t * t - 6.0 * t + 2.0) / 6.0, (3.0 * t * t - 4.0 * t - 1.0) / 2.0,
                -(3.0 * t * t - 2.0 * t - 2.0) / 2.0, (3.0 * t * t - 1.0) / 6.0)])
        amount, growth = rho.pow(4.0 / 3.0), 4.0 / 3.0 * rho.pow(1.0 / 3.0)
        for a, b, c in itertools.product(range(4), repeat=3):
            node = ((first[0] + a) * self.shape[1] + first[1] + b) * self.shape[2] + first[2] + c
            by_coordinate = (slope[0][a] * basis[1][b] * basis[2][c],
                             basis[0][a] * slope[1][b] * basis[2][c],
                             basis[0][a] * basis[1][b] * slope[2][c])
            slopes = [amount * sum(chain[k][j] * by_coordinate[j] for j in range(3)) for k in range(3)]
            slopes[0] = slopes[0] + growth * basis[0][a] * basis[1][b] * basis[2][c]
            yield node, slopes

    def potentials(
        self, functions: torch.Tensor, rho: torch.Tensor, grad_norm: torch.Tensor, tau: torch.Tensor
    ) -> torch.Tensor:
        r"""``[3, N, D]`` derivatives of :math:`n^{4/3}g(x)` with respect to :math:`n`,
        :math:`|\nabla n|` and :math:`\tau`, for each column :math:`g` of ``functions``, ``[nodes, D]``.
        """

        out = torch.zeros(3, len(rho), functions.shape[1], dtype=torch.float64)
        for node, slopes in self._slopes(rho, grad_norm, tau):
            at_node = functions[node]
            for k in range(3):
                out[k] += slopes[k][:, None] * at_node
        return out

    def deposit_change(
        self,
        quadrature_weights: torch.Tensor,
        rho: torch.Tensor,
        grad_norm: torch.Tensor,
        tau: torch.Tensor,
        changes: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        r"""``[nodes, D]`` first-order changes of :meth:`deposit` for ``D`` changes of the density.

        ``changes`` are those of :math:`n`, :math:`|\nabla n|` and :math:`\tau`, ``[N, D]`` each.
        """

        out = torch.zeros(self.size, changes[0].shape[1], dtype=torch.float64)
        weighted = [quadrature_weights[:, None] * change for change in changes]
        for node, slopes in self._slopes(rho, grad_norm, tau):
            out.index_add_(0, node, sum(s[:, None] * c for s, c in zip(slopes, weighted)))
        return out

    def model_inputs(self) -> dict[str, torch.Tensor]:
        """Spin densities, gradients and kinetic energy densities at the nodes."""

        rho = self.density
        kf = _KF * rho.pow(1.0 / 3.0)
        grad_norm = 2.0 * kf * rho * self.s
        tau = self.alpha * _TAU_UNIF * rho.pow(5.0 / 3.0) + grad_norm.pow(2) / (8.0 * rho)
        gradient = torch.zeros(self.size, 3, dtype=torch.float64)
        gradient[:, 0] = 0.5 * grad_norm
        return {
            "rho_up": 0.5 * rho,
            "rho_down": 0.5 * rho,
            "grad_rho_up": gradient,
            "grad_rho_down": gradient,
            "tau_up": 0.5 * tau,
            "tau_down": 0.5 * tau,
            "quadrature_weights": torch.ones(self.size, dtype=torch.float64),
        }

    def learned_enhancement(self, model: torch.nn.Module) -> torch.Tensor:
        r""":math:`g_\theta(x_a)=(e_{\rm xc}^\theta-e_{\rm xc}^{\rm r2SCAN})/n^{4/3}` at the nodes.

        For a model that returns its anchor densities, i.e. ``bounded-mgga``.
        Differentiable with respect to the parameters.
        """

        output = model(**self.model_inputs())
        change = (
            output.xc_energy_density
            - output.anchor_exchange_energy_density
            - output.anchor_correlation_energy_density
        )
        return change / self.density.pow(4.0 / 3.0)
