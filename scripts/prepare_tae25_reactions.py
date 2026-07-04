#!/usr/bin/env python3
"""Prepare MSR-ACC/TAE25 atomization labels for ACHA frozen-density training."""

from __future__ import annotations

import argparse
from pathlib import Path

from attn_dft.skala_data import (
    TAE25_REFERENCE_KEY,
    element_counts,
    iter_tae25_records,
    write_atomization_reactions,
    write_tae25_index,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="TAE25 zip, JSON, or directory.")
    parser.add_argument("--index", required=True, type=Path, help="Output JSONL molecule index.")
    parser.add_argument("--reactions", required=True, type=Path, help="Output atomization reactions JSON.")
    parser.add_argument("--reference-key", default=TAE25_REFERENCE_KEY)
    parser.add_argument("--limit", default=None, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = list(iter_tae25_records(args.input, reference_key=args.reference_key))
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        records = records[: args.limit]
    if not records:
        raise ValueError("no TAE25 records found")
    records_tuple = tuple(records)
    write_tae25_index(records_tuple, args.index)
    write_atomization_reactions(records_tuple, args.reactions)
    elements = sorted({symbol for record in records_tuple for symbol in record.symbols})
    counts = element_counts(tuple(symbol for record in records_tuple for symbol in record.symbols))
    print(f"records,{len(records_tuple)}")
    print(f"reference_key,{args.reference_key}")
    print(f"reference_units,hartree")
    print(f"elements,{','.join(elements)}")
    print(f"atom_counts,{counts}")
    print(f"index,{args.index}")
    print(f"reactions,{args.reactions}")


if __name__ == "__main__":
    main()
