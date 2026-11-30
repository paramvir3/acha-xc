r"""Loading a checkpoint must not execute code from it.

``load_model`` used ``torch.load(weights_only=False)``, the full unpickler: a
file whose pickle names a callable runs that callable on load, so opening a
downloaded checkpoint was as dangerous as running a downloaded script.  Every
checkpoint this package writes holds only tensors and plain values, so the
restricted unpickler loads all of them.  The first test fails on that code.
"""

import tempfile
import unittest
from pathlib import Path

import torch

from attn_dft.checkpoints import (
    build_model,
    checkpoint_payload,
    load_model,
    read_checkpoint,
)

CALLS: list[str] = []


def _record(tag: str) -> str:
    """Stands in for an attacker's payload: it only records that it ran."""

    CALLS.append(tag)
    return tag


class _Payload:
    def __reduce__(self):
        return (_record, ("executed",))


class _Plain:
    """An arbitrary object; harmless, but not a tensor or a plain value."""


CONFIG = {"architecture": "semilocal-ac", "hidden_dim": 8, "num_layers": 1,
          "nonlocal_mode": "local"}


class CheckpointSafetyTests(unittest.TestCase):
    def setUp(self):
        CALLS.clear()
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "checkpoint.pt"

    def tearDown(self):
        self.directory.cleanup()

    def test_a_crafted_checkpoint_is_refused_and_its_payload_never_runs(self):
        payload = checkpoint_payload(build_model(CONFIG).double(), CONFIG)
        payload["note"] = _Payload()
        torch.save(payload, self.path)
        with self.assertRaises(ValueError):
            load_model(self.path)
        with self.assertRaises(ValueError):
            read_checkpoint(self.path)
        self.assertEqual(CALLS, [])

    def test_a_checkpoint_written_by_this_package_loads_safely_and_exactly(self):
        torch.manual_seed(0)
        model = build_model(CONFIG).double()
        torch.save(checkpoint_payload(model, CONFIG, stage="test", epoch=3, seed=0), self.path)
        loaded, config = load_model(self.path)
        self.assertEqual(config["architecture"], "semilocal-ac")
        self.assertEqual(read_checkpoint(self.path)["epoch"], 3)
        reference = model.state_dict()
        for name, tensor in loaded.state_dict().items():
            self.assertTrue(torch.equal(tensor, reference[name]), name)

    def test_trusted_opts_in_to_the_full_unpickler(self):
        torch.save({"state_dict": {}, "extra": _Plain()}, self.path)
        with self.assertRaises(ValueError):
            read_checkpoint(self.path)
        self.assertIsInstance(read_checkpoint(self.path, trusted=True)["extra"], _Plain)


if __name__ == "__main__":
    unittest.main()
