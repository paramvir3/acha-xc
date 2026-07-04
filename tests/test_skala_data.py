import json
import tempfile
import unittest
from pathlib import Path
import zipfile

from attn_dft.skala_data import (
    atom_record_id,
    atomization_reaction,
    iter_tae25_records,
    molecule_record_id,
    read_tae25_index,
    write_tae25_index,
)


def fake_record():
    return {
        "name": "CH4",
        "symbols": ["C", "H", "H", "H", "H"],
        "atomic_numbers": [6, 1, 1, 1, 1],
        "geometry": [
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            -1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            -1.0,
            0.0,
        ],
        "molecular_charge": 0.0,
        "molecular_multiplicity": 1,
        "extras": {"tae@w1-f12": 0.666},
    }


class SkalaDataTests(unittest.TestCase):
    def test_parse_zip_and_atomization_stoichiometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "tae25_valid.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("msr-acc/tae25/example.json", json.dumps(fake_record()))
            records = iter_tae25_records(zip_path)
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record.record_id, "example")
            self.assertEqual(record.geometry_bohr[1], (1.0, 0.0, 0.0))
            self.assertEqual(record.tae_hartree, 0.666)

            reaction = atomization_reaction(record)
            self.assertEqual(reaction["stoich"][molecule_record_id("example")], -1.0)
            self.assertEqual(reaction["stoich"][atom_record_id("C")], 1.0)
            self.assertEqual(reaction["stoich"][atom_record_id("H")], 4.0)
            self.assertEqual(reaction["reference_energy"], 0.666)

    def test_index_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "example.json"
            json_path.write_text(json.dumps(fake_record()), encoding="utf-8")
            index_path = Path(tmp) / "index.jsonl"
            records = iter_tae25_records(json_path)
            write_tae25_index(records, index_path)
            loaded = read_tae25_index(index_path)
            self.assertEqual(loaded, records)

    def test_missing_reference_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = fake_record()
            del data["extras"]["tae@w1-f12"]
            json_path = Path(tmp) / "bad.json"
            json_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                iter_tae25_records(json_path)


if __name__ == "__main__":
    unittest.main()
