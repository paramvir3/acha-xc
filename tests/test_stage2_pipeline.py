"""Stage 2 from a molecule index to self-consistent errors, through the three scripts.

Three small molecules in a small basis.  The references are r2SCAN's own atomization
energies plus a known shift, so the fit has something to learn and the start is known.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from attn_dft.checkpoints import load_model
from attn_dft.reaction_fit import ReactionEnergies
from attn_dft.reaction_tables import load_dataset

try:
    import pyscf  # noqa: F401
    HAVE_PYSCF = True
except ImportError:  # pragma: no cover
    HAVE_PYSCF = False

ROOT = Path(__file__).resolve().parents[1]
MOLECULES = {
    "hydrogen fluoride": (("H", "F"), ((0.0, 0.0, 0.0), (0.0, 0.0, 1.7328)), 0.22),
    "lithium hydride": (("Li", "H"), ((0.0, 0.0, 0.0), (0.0, 0.0, 3.0139)), 0.09),
    "water": (("O", "H", "H"), ((0.0, 0.0, 0.2217), (0.0, 1.4309, -0.8867), (0.0, -1.4309, -0.8867)), 0.37),
}
NUMBERS = {"H": 1, "Li": 3, "O": 8, "F": 9}


def run(script: str, *arguments: object) -> str:
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1")
    done = subprocess.run(
        [sys.executable, "-W", "ignore", str(ROOT / "scripts" / script), *map(str, arguments)],
        capture_output=True, text=True, env=environment, check=False,
    )
    if done.returncode:
        raise AssertionError(f"{script} failed:\n{done.stdout}\n{done.stderr}")
    return done.stdout


@unittest.skipUnless(HAVE_PYSCF, "PySCF is not installed")
class Stage2PipelineTest(unittest.TestCase):
    def test_from_index_to_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            index = folder / "index.jsonl"
            index.write_text("".join(json.dumps({
                "record_id": f"m{k}", "source_path": "test", "name": title, "symbols": list(symbols),
                "atomic_numbers": [NUMBERS[s] for s in symbols], "geometry_bohr": geometry,
                "charge": 0, "multiplicity": 1, "tae_hartree": energy,
            }) + "\n" for k, (title, (symbols, geometry, energy)) in enumerate(MOLECULES.items())))
            build = ("build_reaction_tables.py", "--molecules", index, "--work-dir", folder / "tables",
                     "--output", folder / "data.pt", "--workers", 1, "--basis", "def2-svp",
                     "--start-basis", "def2-svp", "--no-dispersion")
            plain = ReactionEnergies(self.built(run(*build, "--no-response"), folder))
            self.assertFalse(plain.relaxes)
            output = run(*build)
            self.assertIn("to_compute,3", output, "only the response tables are missing")
            energies = ReactionEnergies(self.built(output, folder))
            self.assertTrue(energies.relaxes)
            self.assertTrue(torch.equal(plain.base_error, energies.base_error))
            self.assertIn("to_compute,0", run(*build), "a third run must reuse everything")
            self.assertLess(float(energies.base_error.abs().max()), 25.0)

            output = run("fit_reactions.py", "--dataset", folder / "data.pt", "--output", folder / "fit.pt",
                         "--atoms-weight", 0, "--wall-weight", 0, "--folds", 3, "--ridge", 0.001,
                         "--max-steps", 6)
            self.assertIn("no dispersion energies", output)
            self.assertIn("without the gain", output)
            model, config = load_model(folder / "fit.pt", dtype=torch.float64)
            self.assertEqual(config["architecture"], "bounded-mgga")
            with torch.no_grad():
                after = energies.errors(model)
            self.assertLess(float(after.abs().mean()), 0.5 * float(energies.base_error.abs().mean()))

            output = run("evaluate_reactions.py", "--checkpoint", folder / "fit.pt", "--left-out",
                         "--dataset", folder / "data.pt", "--tables", folder / "tables",
                         "--output", folder / "errors.pt", "--workers", 1)
            self.assertIn("3 of 3 reactions self-consistent", output)
            errors = torch.load(folder / "errors.pt", weights_only=True)
            predicted = torch.load(folder / "fit.pt", weights_only=True)["left_out_errors"] - errors["fixed"]
            change = errors["self_consistent"] - errors["fixed"]
            self.assertGreater(float(change.abs().max()), 0.02)
            self.assertLess(float((predicted - change).abs().max()), 0.4 * float(change.abs().max()))

    def built(self, output: str, folder: Path) -> dict:
        self.assertIn("reactions,3", output)
        dataset = load_dataset(folder / "data.pt")
        self.assertEqual(dataset["metadata"]["left_out"], [])
        return dataset


if __name__ == "__main__":
    unittest.main()
