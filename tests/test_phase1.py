r"""Phase 1 of the November 2026 review: what the network may learn, and limits.

* The learned terms are gated by ``(1 - theta)`` only, so they enter the energy
  at ``O(G) = O(s^2)`` and the second-order gradient coefficient of exchange is
  learnable.  With the old double gate it was frozen at 0.050 for every
  parameter value.
* The exchange hole is non-positive (``gbar_x <= 1``), imposed at the
  constraint nodes, so the exchange energy density cannot change sign and the
  learnable gradient coefficient stays in a physical window.
* Correlation deviations carry ``r_s/(1 + r_s)``, so their energy stays bounded
  as the density is compressed.
* The production default has no nonlocal block.
"""

import math
import unittest

import torch

from attn_dft.checkpoints import MODEL_CONFIG_DEFAULTS
from attn_dft.model import ACHARadialHoleFunctional


def _randomized(model: torch.nn.Module, seed: int, sigma: float = 0.3) -> torch.nn.Module:
    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(sigma * torch.randn_like(parameter))
    return model


def _slowly_varying(s: float, n: float = 1.0, points: int = 8) -> dict:
    """Unpolarized density with reduced gradient ``s`` and ``alpha_sigma = 1``."""

    k_f = (3.0 * math.pi**2 * n) ** (1.0 / 3.0)
    grad = torch.zeros(points, 3, dtype=torch.float64)
    grad[:, 0] = k_f * n * s                     # |grad n| / 2 per spin
    tau_unif = 0.3 * (3.0 * math.pi**2) ** (2.0 / 3.0) * n ** (5.0 / 3.0)
    tau = torch.full((points,), (tau_unif + (2.0 * k_f * n * s) ** 2 / (8.0 * n)) / 2.0,
                     dtype=torch.float64)
    rho = torch.full((points,), n / 2.0, dtype=torch.float64)
    return dict(rho_up=rho, rho_down=rho.clone(), grad_rho_up=grad, grad_rho_down=grad.clone(),
                tau_up=tau, tau_down=tau.clone(),
                quadrature_weights=torch.ones(points, dtype=torch.float64),
                grid_positions=torch.zeros(points, 3, dtype=torch.float64))


def _gradient_coefficient(model: torch.nn.Module, s: float = 0.005) -> float:
    slater = -0.75 * (3.0 / math.pi) ** (1.0 / 3.0)
    with torch.no_grad():
        energy = float(model(**_slowly_varying(s)).total_xc_energy) / 8.0
    return (energy / slater - 1.0) / s**2


class Phase1Tests(unittest.TestCase):
    def test_production_default_has_no_nonlocal_block(self):
        self.assertEqual(MODEL_CONFIG_DEFAULTS["nonlocal_mode"], "local")
        self.assertNotIn("lambda_nodes", MODEL_CONFIG_DEFAULTS)

    def test_every_entry_point_has_the_same_default_network(self):
        """The config's per-architecture default network matches each class's own."""

        import inspect

        from attn_dft import SemilocalACFunctional
        from attn_dft.bounded_mgga import BoundedMetaGGA
        from attn_dft.checkpoints import DEFAULT_NETWORK, model_config
        from attn_dft.radial_hole import LocalRadialHoleTransport

        self.assertEqual((MODEL_CONFIG_DEFAULTS["hidden_dim"], MODEL_CONFIG_DEFAULTS["num_layers"]),
                         (None, None))
        for architecture, cls in (("bounded-mgga", BoundedMetaGGA),
                                  ("semilocal-ac", SemilocalACFunctional),
                                  ("hole", ACHARadialHoleFunctional),
                                  ("hole", LocalRadialHoleTransport)):
            config = model_config({"architecture": architecture})
            self.assertEqual((config["hidden_dim"], config["num_layers"]),
                             DEFAULT_NETWORK[architecture])
            signature = inspect.signature(cls.__init__).parameters
            self.assertEqual((signature["hidden_dim"].default, signature["num_layers"].default),
                             DEFAULT_NETWORK[architecture], cls.__name__)

    def test_gradient_coefficient_is_learnable_and_physical(self):
        untrained = ACHARadialHoleFunctional(
            hidden_dim=32, num_layers=2, exchange_only=True, use_dispersion=False
        ).double()
        prior = _gradient_coefficient(untrained)
        # The untrained hole is the exact Fermi hole, i.e. Slater exchange, so
        # mu = 0.  (The 0.050 seen before was the 2.4% fit error of the old
        # least-squares seed, not physics.)
        self.assertLess(abs(prior), 1.0e-3)
        moved = []
        for seed in (1, 2, 3):
            model = _randomized(ACHARadialHoleFunctional(
                hidden_dim=32, num_layers=2, exchange_only=True, use_dispersion=False
            ).double(), seed)
            mu = _gradient_coefficient(model)
            moved.append(abs(mu - prior))
            # exchange-hole sign and positivity bound the enhancement per spin to
            # [0, 1.2993], hence mu to [-4, 4 x 0.2993]
            self.assertGreaterEqual(mu, -4.0 - 1e-6)
            self.assertLessEqual(mu, 4.0 * 0.2993 + 1e-6)
        # the old double gate left mu at the prior value as s -> 0 for every draw
        self.assertGreater(max(moved), 0.05)

    def test_exchange_energy_density_is_non_positive_without_the_cap(self):
        """The exchange-hole sign row, not the Lieb-Oxford cap, keeps e_x <= 0."""

        generator = torch.Generator().manual_seed(0)
        points = 400
        rho_up = torch.rand(points, generator=generator, dtype=torch.float64) + 0.05
        rho_down = torch.rand(points, generator=generator, dtype=torch.float64) + 0.05
        inputs = dict(
            rho_up=rho_up, rho_down=rho_down,
            grad_rho_up=torch.randn(points, 3, generator=generator, dtype=torch.float64) * 0.3,
            grad_rho_down=torch.randn(points, 3, generator=generator, dtype=torch.float64) * 0.3,
            tau_up=torch.rand(points, generator=generator, dtype=torch.float64) + 0.4,
            tau_down=torch.rand(points, generator=generator, dtype=torch.float64) + 0.4,
            quadrature_weights=torch.full((points,), 0.01, dtype=torch.float64),
            grid_positions=torch.zeros(points, 3, dtype=torch.float64),
        )
        for seed in (1, 2, 3):
            model = _randomized(ACHARadialHoleFunctional(
                hidden_dim=32, num_layers=2, exchange_only=True,
                enforce_lieb_oxford=False, use_dispersion=False,
            ).double(), seed)
            with torch.no_grad():
                density = model(**inputs).energy_density
            self.assertLessEqual(float(density.max()), 1e-12, f"seed {seed}")

    def test_correlation_deviation_energy_stays_finite_under_compression(self):
        radius = torch.linspace(1e-3, 12.0, 3000, dtype=torch.float64)
        weight = 4.0 * math.pi * radius**2 * (radius[1] - radius[0])
        zeta = 27.0 / 16.0

        def compressed(gamma: float) -> dict:
            n = 2.0 * zeta**3 / math.pi * torch.exp(-2.0 * zeta * radius) * gamma**3
            grad = torch.zeros(len(radius), 3, dtype=torch.float64)
            grad[:, 0] = -zeta * gamma * n
            tau = 1.3 * (grad**2).sum(-1) / (4.0 * n)
            return dict(rho_up=n / 2, rho_down=n / 2, grad_rho_up=grad, grad_rho_down=grad.clone(),
                        tau_up=tau, tau_down=tau.clone(), quadrature_weights=weight / gamma**3,
                        grid_positions=torch.stack([radius / gamma, 0 * radius, 0 * radius], -1))

        for seed in (1, 2):
            model = _randomized(ACHARadialHoleFunctional(
                hidden_dim=32, num_layers=2, use_dispersion=False
            ).double(), seed)
            switched_off = ACHARadialHoleFunctional(
                hidden_dim=32, num_layers=2, use_dispersion=False
            ).double()
            switched_off.load_state_dict(model.state_dict())
            with torch.no_grad():
                for head in (switched_off.transport.opposite_spin_head,
                             switched_off.transport.same_spin_correlation_head):
                    for parameter in head.parameters():
                        parameter.zero_()
                deviation = [
                    float(model(**compressed(g)).total_xc_energy)
                    - float(switched_off(**compressed(g)).total_xc_energy)
                    for g in (1.0, 1000.0)
                ]
            # O(gamma) growth would make the second at least ~100x the first
            self.assertLess(abs(deviation[1]), 10.0 * abs(deviation[0]) + 1e-3, f"seed {seed}")


if __name__ == "__main__":
    unittest.main()
