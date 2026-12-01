r"""A one-electron density has no correlation energy, for any parameters.

The hole model blended its correlation as ``G e_os + (1 - G) e_c^LSDA``.  For a
one-electron density the opposite-spin term vanishes, but ``1 - G`` does not:
at alpha = 0, G = 1 - exp[-4(1 + s^2)], so ``(1 - G)`` of the LSDA correlation
leaked -- measured -0.023 mEh in hydrogen.  Self-correlation freedom is one of
the exact conditions SCAN and TPSS impose, and the adiabatic-connection model
already satisfied it; the hole model now does too.
"""

import math
import unittest

import torch

from attn_dft.energy import spin_lda_xc_energy_density
from attn_dft.radial_hole import LocalRadialHoleTransport
from attn_dft.stages import hydrogenic_one_electron_density, uniform_gas_cell

DTYPE = torch.float64
FIELDS = ("rho_up", "rho_down", "grad_rho_up", "grad_rho_down", "tau_up", "tau_down",
          "quadrature_weights")


def _draw(exchange_only, seed, scale=1.5):
    torch.manual_seed(0)
    model = LocalRadialHoleTransport(hidden_dim=16, num_layers=1,
                                     exchange_only=exchange_only).double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(scale * torch.randn(parameter.shape, generator=generator, dtype=DTYPE))
    return model.eval()


class OneElectronCorrelationTests(unittest.TestCase):
    def test_hydrogenic_densities_have_exactly_no_correlation(self):
        """E_xc equals the exchange-only E_x for every Z and every draw."""

        for atomic_number in (1.0, 3.0):
            case = hydrogenic_one_electron_density(atomic_number, n_radial=96)
            arguments = {key: case[key] for key in FIELDS}
            for seed in range(3):
                with torch.no_grad():
                    full = float(_draw(False, seed)(**arguments).xc_energy)
                    exchange = float(_draw(True, seed)(**arguments).xc_energy)
                self.assertLess(abs(full - exchange), 1.0e-14 * abs(exchange),
                                (atomic_number, seed))

    def test_the_uniform_gas_limit_is_untouched(self):
        for rs in (0.5, 2.0, 8.0):
            for zeta in (0.0, 0.7):
                density = 3.0 / (4.0 * math.pi * rs**3)
                cell = uniform_gas_cell(0.5 * density * (1 + zeta), 0.5 * density * (1 - zeta), n_side=4)
                arguments = {key: cell[key] for key in FIELDS}
                reference = float((spin_lda_xc_energy_density(cell["rho_up"], cell["rho_down"])
                                   * cell["quadrature_weights"]).sum())
                with torch.no_grad():
                    energy = float(_draw(False, 2)(**arguments).xc_energy)
                self.assertLess(abs(energy - reference), 1.0e-13 * abs(reference), (rs, zeta))

    def test_a_two_electron_singlet_keeps_its_correlation(self):
        case = hydrogenic_one_electron_density(2.0, n_radial=96)
        arguments = {key: case[key] for key in FIELDS}
        singlet = dict(arguments)
        for spin in ("up", "down"):           # the same orbital, one electron of each spin
            singlet[f"rho_{spin}"] = arguments["rho_up"]
            singlet[f"grad_rho_{spin}"] = arguments["grad_rho_up"]
            singlet[f"tau_{spin}"] = arguments["tau_up"]
        # Untrained, the correlation is the analytic prior: negative and tens
        # of mEh.  With arbitrary weights the test asks only that it survive.
        torch.manual_seed(0)
        untrained = LocalRadialHoleTransport(hidden_dim=16, num_layers=1).double().eval()
        torch.manual_seed(0)
        untrained_x = LocalRadialHoleTransport(hidden_dim=16, num_layers=1,
                                               exchange_only=True).double().eval()
        with torch.no_grad():
            prior = float(untrained(**singlet).xc_energy) - float(untrained_x(**singlet).xc_energy)
            full = _draw(False, 0)
            exchange = LocalRadialHoleTransport(hidden_dim=16, num_layers=1,
                                                exchange_only=True).double().eval()
            exchange.load_state_dict(full.state_dict())   # the same parameters
            drawn = float(full(**singlet).xc_energy) - float(exchange(**singlet).xc_energy)
        self.assertLess(prior, -1.0e-2)
        # not masked: a masked channel would leave ~1e-15
        self.assertGreater(abs(drawn), 1.0e-4, drawn)


if __name__ == "__main__":
    unittest.main()
