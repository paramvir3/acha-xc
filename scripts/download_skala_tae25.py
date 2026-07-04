#!/usr/bin/env python3
"""Download the released MSR-ACC/TAE25 archives used by Skala."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

from attn_dft.skala_data import TAE25_RECORD_URL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--split",
        action="append",
        choices=["train", "valid", "all", "pseudocode"],
        help="Archive to download. Repeat for multiple splits. Default: train and valid.",
    )
    parser.add_argument("--record-url", default=TAE25_RECORD_URL)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_for_split(record: dict, split: str) -> dict:
    expected = {
        "train": "msr-acc_tae25_train.zip",
        "valid": "msr-acc_tae25_valid.zip",
        "all": "msr-acc_tae25_all.zip",
        "pseudocode": "molecular-graph-generation-pseudocode.txt",
    }[split]
    for file_info in record["files"]:
        if file_info["key"] == expected:
            return file_info
    raise ValueError(f"record does not contain {expected}")


def download_file(file_info: dict, output_dir: Path, force: bool = False) -> Path:
    output_path = output_dir / file_info["key"]
    checksum = file_info.get("checksum", "")
    expected_md5 = checksum.removeprefix("md5:") if checksum.startswith("md5:") else None
    if output_path.exists() and not force:
        if expected_md5 is None:
            print(f"exists,{output_path}")
            return output_path
        actual = md5_file(output_path)
        if actual == expected_md5:
            print(f"exists,{output_path},md5,{actual}")
            return output_path
        print(
            f"checksum mismatch for existing {output_path}: {actual} != {expected_md5}; redownloading",
            file=sys.stderr,
        )

    url = file_info["links"]["self"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5()
    total = 0
    next_report = 50 * 1024 * 1024
    start = time.time()
    with urllib.request.urlopen(url, timeout=60) as response, output_path.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            digest.update(chunk)
            total += len(chunk)
            if total >= next_report:
                mb = total / (1024 * 1024)
                rate = mb / max(time.time() - start, 1.0e-9)
                print(f"progress,{output_path.name},{mb:.0f}MiB,{rate:.1f}MiB/s")
                next_report += 50 * 1024 * 1024
    actual = digest.hexdigest()
    if expected_md5 is not None and actual != expected_md5:
        raise RuntimeError(f"md5 mismatch for {output_path}: expected {expected_md5}, got {actual}")
    print(f"downloaded,{output_path},bytes,{total},md5,{actual}")
    return output_path


def main() -> None:
    args = parse_args()
    splits = args.split or ["train", "valid"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(args.record_url, timeout=60) as response:
        record = json.loads(response.read().decode("utf-8"))
    manifest_path = args.output_dir / "zenodo_tae25_record.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"manifest,{manifest_path}")
    if args.manifest_only:
        for split in splits:
            file_info = file_for_split(record, split)
            print(
                f"available,{split},{file_info['key']},bytes,{file_info['size']},"
                f"checksum,{file_info.get('checksum')}"
            )
        return
    for split in splits:
        download_file(file_for_split(record, split), args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
