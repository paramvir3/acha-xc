"""Phase 1, items 4, 5 and the C^0 clamps: what was removed and what was smoothed.

* The lambda-curve head is gone; a checkpoint that used it is refused with a
  clear message rather than mis-loaded.
* The three-point ISI anchor is gone: the interpolation field has seven inputs
  and no ISI mixing weight.
* The minimum in ``w_inf_eff`` and the clamp of the anchor are C^1, equal to
  the hard versions outside a narrow window, and never cross the bounds.
"""

import unittest

import torch

from attn_dft import SemilocalACFunctional
from attn_dft.ac_interpolation import _smooth_min_zero, _smooth_unit_clamp
from attn_dft.checkpoints import build_model


def _slope(function, x: torch.Tensor) -> torch.Tensor:
    x = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(function(x).sum(), x)
    return grad


class RemovalTests(unittest.TestCase):
    def test_no_lambda_curve_and_no_isi(self):
        model = SemilocalACFunctional(hidden_dim=8, num_layers=1)
        names = {name for name, _ in model.named_parameters()}
        self.assertFalse(any("lambda_curve" in name or "isi" in name for name in names))
        first = next(m for m in model.encoder.modules() if isinstance(m, torch.nn.Linear))
        self.assertEqual(first.in_features, 7)   # 5 scaling features, r_s, eta

    def test_a_lambda_curve_checkpoint_is_refused(self):
        with self.assertRaisesRegex(ValueError, "lambda-curve head"):
            build_model({"architecture": "semilocal-ac", "lambda_nodes": 8})
        build_model({"architecture": "semilocal-ac", "lambda_nodes": 0})   # harmless


class SmoothClampTests(unittest.TestCase):
    def test_smooth_min_is_c1_exact_outside_and_never_above(self):
        width = torch.tensor(0.1, dtype=torch.float64)
        x = torch.linspace(-0.5, 0.5, 2001, dtype=torch.float64)
        value = _smooth_min_zero(x, width.expand_as(x))
        hard = torch.clamp(x, max=0.0)
        self.assertTrue(torch.all(value <= hard + 1e-15))
        outside = x.abs() >= 0.1
        torch.testing.assert_close(value[outside], hard[outside], rtol=0, atol=0)
        slope = _slope(lambda t: _smooth_min_zero(t, width.expand_as(t)), x)
        self.assertLess(float((slope[1:] - slope[:-1]).abs().max()), 0.01)   # no jump
        # zero width falls back to the hard minimum
        torch.testing.assert_close(_smooth_min_zero(x, torch.zeros_like(x)), hard)

    def test_smooth_unit_clamp_is_c1_and_stays_inside(self):
        eps = 1.0e-2
        x = torch.linspace(-0.2, 1.2, 4001, dtype=torch.float64)
        value = _smooth_unit_clamp(x, eps)
        self.assertGreaterEqual(float(value.min()), eps)
        self.assertLessEqual(float(value.max()), 1.0 - eps)
        inside = (x >= 2 * eps) & (x <= 1 - 2 * eps)
        torch.testing.assert_close(value[inside], x[inside], rtol=0, atol=1e-15)
        slope = _slope(lambda t: _smooth_unit_clamp(t, eps), x)
        self.assertLess(float((slope[1:] - slope[:-1]).abs().max()), 0.05)


if __name__ == "__main__":
    unittest.main()
