"""Utilities for the released MSR-ACC/TAE25 data used by Skala."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import zipfile

TAE25_RECORD_URL = "https://zenodo.org/api/records/17629321"
TAE25_CONCEPT_DOI = "10.5281/zenodo.15387279"
TAE25_RECORD_DOI = "10.5281/zenodo.17629321"
TAE25_REFERENCE_KEY = "tae@w1-f12"


@dataclass(frozen=True)
class TAE25Molecule:
    """A neutral-molecule total atomization energy record in Hartree."""

    record_id: str
    source_path: str
    name: str
    symbols: tuple[str, ...]
    atomic_numbers: tuple[int, ...]
    geometry_bohr: tuple[tuple[float, float, float], ...]
    charge: int
    multiplicity: int
    tae_hartree: float
    reference_key: str = TAE25_REFERENCE_KEY

    @property
    def molecule_id(self) -> str:
        return molecule_record_id(self.record_id)


def molecule_record_id(record_id: str) -> str:
    """Return the frozen-density dataset id for one TAE25 molecule."""

    return f"tae25:{record_id}"


def atom_record_id(symbol: str) -> str:
    """Return the frozen-density dataset id for one isolated neutral atom."""

    return f"atom:{symbol}"


def element_counts(symbols: tuple[str, ...] | list[str]) -> dict[str, int]:
    """Count chemical symbols while keeping plain JSON-serializable integers."""

    return {symbol: int(count) for symbol, count in sorted(Counter(symbols).items())}


def atomization_reaction(record: TAE25Molecule) -> dict:
    """Build ``molecule -> separated neutral atoms`` stoichiometry.

    The MSR-ACC/TAE25 label ``tae@w1-f12`` is positive for total atomization:
    ``sum_Z n_Z E(Z atom) - E(molecule)``.  The stoichiometric coefficients
    therefore use ``-1`` for the molecule and ``+n_Z`` for the product atoms.
    """

    stoich = {record.molecule_id: -1.0}
    for symbol, count in element_counts(record.symbols).items():
        stoich[atom_record_id(symbol)] = float(count)
    return {
        "stoich": stoich,
        "reference_energy": record.tae_hartree,
        "metadata": {
            "record_id": record.record_id,
            "source_path": record.source_path,
            "name": record.name,
            "reference_key": record.reference_key,
            "reference_units": "hartree",
            "reaction": "molecule_to_separated_neutral_atoms",
        },
    }


def record_to_json_dict(record: TAE25Molecule) -> dict:
    """Convert a parsed record to a stable JSON representation."""

    data = asdict(record)
    data["symbols"] = list(record.symbols)
    data["atomic_numbers"] = list(record.atomic_numbers)
    data["geometry_bohr"] = [list(row) for row in record.geometry_bohr]
    return data


def record_from_json_dict(data: dict) -> TAE25Molecule:
    """Load a :class:`TAE25Molecule` from ``record_to_json_dict`` output."""

    return TAE25Molecule(
        record_id=str(data["record_id"]),
        source_path=str(data["source_path"]),
        name=str(data["name"]),
        symbols=tuple(str(symbol) for symbol in data["symbols"]),
        atomic_numbers=tuple(int(number) for number in data["atomic_numbers"]),
        geometry_bohr=tuple(
            (float(row[0]), float(row[1]), float(row[2])) for row in data["geometry_bohr"]
        ),
        charge=int(data["charge"]),
        multiplicity=int(data["multiplicity"]),
        tae_hartree=float(data["tae_hartree"]),
        reference_key=str(data.get("reference_key", TAE25_REFERENCE_KEY)),
    )


def parse_tae25_json(
    data: dict,
    source_path: str,
    reference_key: str = TAE25_REFERENCE_KEY,
) -> TAE25Molecule:
    """Parse one QCSchema-like MSR-ACC/TAE25 JSON molecule."""

    symbols = tuple(str(symbol) for symbol in data["symbols"])
    atomic_numbers = tuple(int(number) for number in data["atomic_numbers"])
    if len(symbols) != len(atomic_numbers):
        raise ValueError(f"{source_path}: symbols and atomic_numbers length mismatch")

    geometry_flat = [float(value) for value in data["geometry"]]
    if len(geometry_flat) != 3 * len(symbols):
        raise ValueError(f"{source_path}: geometry length is not 3 * n_atoms")
    geometry_bohr = tuple(
        (geometry_flat[index], geometry_flat[index + 1], geometry_flat[index + 2])
        for index in range(0, len(geometry_flat), 3)
    )

    extras = data.get("extras", {})
    if reference_key not in extras:
        raise ValueError(f"{source_path}: missing reference key {reference_key!r}")
    reference = extras[reference_key]
    if reference is None:
        raise ValueError(f"{source_path}: reference key {reference_key!r} is null")
    tae_hartree = float(reference)
    if not math.isfinite(tae_hartree) or tae_hartree <= 0.0:
        raise ValueError(f"{source_path}: atomization energy must be finite and positive")

    charge = _integer_field(data.get("molecular_charge", 0), "molecular_charge", source_path)
    multiplicity = _integer_field(
        data.get("molecular_multiplicity", 1),
        "molecular_multiplicity",
        source_path,
    )
    if multiplicity < 1:
        raise ValueError(f"{source_path}: multiplicity must be positive")

    return TAE25Molecule(
        record_id=Path(source_path).stem,
        source_path=source_path,
        name=str(data.get("name", Path(source_path).stem)),
        symbols=symbols,
        atomic_numbers=atomic_numbers,
        geometry_bohr=geometry_bohr,
        charge=charge,
        multiplicity=multiplicity,
        tae_hartree=tae_hartree,
        reference_key=reference_key,
    )


def iter_tae25_records(
    input_path: str | Path,
    reference_key: str = TAE25_REFERENCE_KEY,
) -> tuple[TAE25Molecule, ...]:
    """Read all TAE25 JSON records from a directory, a JSON file, or a zip file."""

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        records = []
        for json_path in sorted(path.rglob("*.json")):
            with json_path.open("r", encoding="utf-8") as handle:
                records.append(parse_tae25_json(json.load(handle), str(json_path), reference_key))
        return tuple(records)
    if path.suffix == ".zip":
        records = []
        with zipfile.ZipFile(path) as archive:
            for name in sorted(item for item in archive.namelist() if item.endswith(".json")):
                records.append(
                    parse_tae25_json(
                        json.loads(archive.read(name).decode("utf-8")),
                        name,
                        reference_key,
                    )
                )
        return tuple(records)
    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            return (parse_tae25_json(json.load(handle), str(path), reference_key),)
    raise ValueError(f"unsupported TAE25 input path: {path}")


def write_tae25_index(records: tuple[TAE25Molecule, ...], output_path: str | Path) -> None:
    """Write parsed TAE25 molecule records as JSON Lines."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record_to_json_dict(record), sort_keys=True))
            handle.write("\n")


def read_tae25_index(input_path: str | Path) -> tuple[TAE25Molecule, ...]:
    """Read JSON Lines written by :func:`write_tae25_index`."""

    records = []
    with Path(input_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(record_from_json_dict(json.loads(line)))
    return tuple(records)


def write_atomization_reactions(
    records: tuple[TAE25Molecule, ...],
    output_path: str | Path,
) -> None:
    """Write atomization reaction metadata for parsed TAE25 records."""

    reactions = [atomization_reaction(record) for record in records]
    elements = sorted({symbol for record in records for symbol in record.symbols})
    payload = {
        "metadata": {
            "source": "MSR-ACC/TAE25",
            "record_doi": TAE25_RECORD_DOI,
            "concept_doi": TAE25_CONCEPT_DOI,
            "reference_key": records[0].reference_key if records else TAE25_REFERENCE_KEY,
            "reference_units": "hartree",
            "n_molecules": len(records),
            "elements": elements,
            "reaction": "molecule_to_separated_neutral_atoms",
        },
        "reactions": reactions,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _integer_field(value: object, field: str, source_path: str) -> int:
    as_float = float(value)
    as_int = int(round(as_float))
    if abs(as_float - as_int) > 1.0e-8:
        raise ValueError(f"{source_path}: {field} must be an integer, got {value!r}")
    return as_int
