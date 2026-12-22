r"""The documented pipeline, run as the README runs it, on a real PySCF dataset.

Build -> Stage 1 -> Stage 2 -> evaluate -> Stage 3, each as a subprocess calling
the shipped script.  Each step was individually tested before and the chain
was still broken in three places: Stage 1 could only emit the hole model, the
evaluation script never loaded its checkpoint's weights, and the production
functional could not consume the records the builder writes.  Only running
the chain finds that kind of defect.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _has_pyscf() -> bool:
    try:
        import pyscf  # noqa: F401
    except Exception:
        return False
    return True


def _run(*args: str) -> str:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run(
        [sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise AssertionError(f"{args[0]} failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout


@unittest.skipUnless(_has_pyscf(), "PySCF is required")
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        work = Path(cls.tmp.name)
        index = work / "index.jsonl"
        with index.open("w") as handle:
            for record_id, bond, tae in (("h2-a", 1.40, 0.1745), ("h2-b", 1.60, 0.1690)):
                handle.write(json.dumps({
                    "record_id": record_id, "source_path": "synthetic", "name": record_id,
                    "symbols": ["H", "H"], "atomic_numbers": [1, 1],
                    "geometry_bohr": [[0.0, 0.0, 0.0], [0.0, 0.0, bond]],
                    "charge": 0, "multiplicity": 1, "tae_hartree": tae,
                }) + "\n")
        cls.dataset = work / "dataset.pt"
        cls.stage1 = work / "stage1.pt"
        cls.stage2 = work / "stage2.pt"
        cls.stage3 = work / "stage3.pt"
        _run("scripts/build_pyscf_frozen_density_dataset.py", "--index", str(index),
             "--output", str(cls.dataset), "--basis", "sto-3g", "--grid-level", "1",
             "--verbose", "0")
        cls.stage1_log = _run(
            "scripts/pretrain_exact_conditions.py", "--output", str(cls.stage1),
            "--epochs", "2", "--hidden-dim", "16", "--num-layers", "1",
            "--n-radial", "24", "--report-every", "0", "--basis", "cc-pvdz",
            "--grid-level", "1", "--fit-atoms", "He,Be", "--validation-atoms", "",
            "--atomization-basis", "")
        cls.stage2_log = _run(
            "scripts/train_acha.py", "--dataset", str(cls.dataset),
            "--output", str(cls.stage2), "--init-checkpoint", str(cls.stage1),
            "--epochs", "3", "--batch-size", "2", "--validation-fraction", "0.5",
            "--lr", "1e-2")
        cls.evaluate_log = _run(
            "scripts/evaluate_acha.py", "--dataset", str(cls.dataset),
            "--checkpoint", str(cls.stage2))
        cls.stage3_log = _run(
            "scripts/train_stage3_scf.py", "--dataset", str(cls.dataset),
            "--init-checkpoint", str(cls.stage2), "--output", str(cls.stage3),
            "--epochs", "1", "--grid-level", "1", "--validation-fraction", "0.5")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_builder_writes_the_fields_that_used_to_break_training(self):
        dataset = torch.load(self.dataset, weights_only=True)
        record = next(iter(dataset["molecules"].values()))
        self.assertIsNotNone(record.get("hf_exchange_energy"))

    def test_every_stage_carries_the_production_architecture(self):
        for path in (self.stage1, self.stage2, self.stage3):
            checkpoint = torch.load(path, weights_only=True)
            self.assertEqual(checkpoint["architecture"], "bounded-mgga", path.name)
            self.assertEqual(checkpoint["model"], "BoundedMetaGGA", path.name)

    def test_evaluation_reports_the_trained_weights(self):
        """The printed MAE must be the checkpoint's, not an untrained model's."""

        from attn_dft.checkpoints import build_model, load_model
        from attn_dft.training import evaluate_reactions

        dataset = torch.load(self.dataset, weights_only=True)
        reactions = list(dataset["reactions"])
        trained, config = load_model(self.stage2)
        fresh = build_model(config).double()
        line = [row for row in self.evaluate_log.splitlines() if row.startswith("all,")][0]
        reported = float(line.split(",")[3])
        expected = evaluate_reactions(trained, dataset, reactions).mae_kcal_mol
        untrained = evaluate_reactions(fresh, dataset, reactions).mae_kcal_mol
        self.assertAlmostEqual(reported, expected, places=6)
        self.assertGreater(abs(reported - untrained), 1.0e-6)

    def test_stage_three_runs_and_converges_its_scfs(self):
        rows = [row.split(",") for row in self.stage3_log.splitlines()
                if row.startswith("1,train")]
        self.assertEqual(len(rows), 1)
        converged, species = int(rows[0][5]), int(rows[0][6])
        self.assertEqual(converged, species)
        self.assertIn("saved,", self.stage3_log)


if __name__ == "__main__":
    unittest.main()
