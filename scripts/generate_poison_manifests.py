#!/usr/bin/env python3
"""Generate poison_manifest.json from existing poisoned manifests and metadata."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


SUPPORTED_ATTACKS = ("backdoor", "label_flipping")


def detect_delimiter(path: Path) -> str:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(8192)

    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
    except csv.Error:
        first_line = sample.splitlines()[0] if sample else ""
        return "\t" if first_line.count("\t") > first_line.count(",") else ","


def read_manifest(path: Path) -> tuple[list[dict[str, str]], int]:
    delimiter = detect_delimiter(path)

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)

        required = {"sample_id", "is_poisoned"}
        fields = set(reader.fieldnames or [])
        missing = required - fields
        if missing:
            raise ValueError(
                f"{path}: missing required columns: {', '.join(sorted(missing))}"
            )

        rows = list(reader)

    return rows, len(rows)


def parse_poison_flag(value: str, row_number: int, path: Path) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(
        f"{path}: invalid is_poisoned value at data row {row_number}: {value!r}"
    )


def build_poison_manifest(
    experiment_dir: Path,
    expected_attack: str,
) -> tuple[dict, int, int]:
    metadata_path = experiment_dir / "metadata.json"
    csv_path = experiment_dir / "manifest_train.csv"

    if not metadata_path.is_file() or not csv_path.is_file():
        raise FileNotFoundError(
            f"{experiment_dir}: expected both manifest_train.csv and metadata.json"
        )

    with metadata_path.open("r", encoding="utf-8-sig") as f:
        metadata = json.load(f)

    rows, total_rows = read_manifest(csv_path)

    sample_ids = []
    seen = set()

    for row_number, row in enumerate(rows, start=2):
        sample_id = (row.get("sample_id") or "").strip()
        if not sample_id:
            raise ValueError(f"{csv_path}: empty sample_id at CSV row {row_number}")
        if sample_id in seen:
            raise ValueError(f"{csv_path}: duplicate sample_id: {sample_id}")
        seen.add(sample_id)

        if parse_poison_flag(row.get("is_poisoned", ""), row_number, csv_path):
            sample_ids.append(sample_id)

    if "poison_count" not in metadata:
        raise ValueError(f"{metadata_path}: missing poison_count")

    expected_poison_count = int(metadata["poison_count"])
    if len(sample_ids) != expected_poison_count:
        raise ValueError(
            f"{experiment_dir}: metadata poison_count={expected_poison_count}, "
            f"but manifest contains {len(sample_ids)} rows marked TRUE"
        )

    if "total_samples" in metadata:
        expected_total = int(metadata["total_samples"])
        if total_rows != expected_total:
            raise ValueError(
                f"{experiment_dir}: metadata total_samples={expected_total}, "
                f"but manifest has {total_rows} rows"
            )

    result = dict(metadata)
    result["attack"] = expected_attack
    result["poisoned_samples"] = sample_ids

    return result, total_rows, len(sample_ids)


def process_attack_root(
    attack: str,
    input_root: Path,
    overwrite: bool,
    dry_run: bool,
) -> tuple[int, int, int]:
    if not input_root.is_dir():
        print(f"ERROR: input directory does not exist: {input_root}", file=sys.stderr)
        return 0, 1, 0

    experiment_dirs = sorted(
        p for p in input_root.glob("*/*")
        if p.is_dir()
        and (p / "manifest_train.csv").is_file()
        and (p / "metadata.json").is_file()
    )

    if not experiment_dirs:
        print(f"No experiment/rate folders found under: {input_root}")
        return 0, 0, 0

    created = 0
    failures = 0

    for experiment_dir in experiment_dirs:
        output_path = experiment_dir / "poison_manifest.json"
        try:
            result, total_count, poison_count = build_poison_manifest(
                experiment_dir, attack
            )

            if output_path.exists() and not overwrite:
                print(f"SKIP (already exists): {output_path}")
                continue

            if dry_run:
                print(
                    f"VALID (dry-run): {experiment_dir} | "
                    f"total={total_count}, poisoned={poison_count}"
                )
                continue

            temp_path = output_path.with_suffix(".json.tmp")
            with temp_path.open("w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=4)
                f.write("\n")
            temp_path.replace(output_path)

            created += 1
            print(
                f"CREATED: {output_path} | "
                f"total={total_count}, poisoned={poison_count}"
            )

        except Exception as exc:
            failures += 1
            print(f"ERROR: {experiment_dir}: {exc}", file=sys.stderr)

    return created, failures, len(experiment_dirs)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create poison_manifest.json for experiment/rate folders "
            "containing manifest_train.csv and metadata.json."
        )
    )
    parser.add_argument(
        "--attack",
        choices=(*SUPPORTED_ATTACKS, "all"),
        default="all",
        help="Attack type to process (default: all).",
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=None,
        help="Explicit input root for a single attack (overrides default data/poisoned/<attack>).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing poison_manifest.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report without writing JSON files.",
    )
    args = parser.parse_args()

    if args.input_root is not None and args.attack == "all":
        parser.error("--input-root requires specifying a single --attack.")

    project_root = Path(__file__).resolve().parents[1]
    attacks = SUPPORTED_ATTACKS if args.attack == "all" else (args.attack,)

    total_created = 0
    total_failures = 0
    total_scanned = 0

    for attack in attacks:
        root = (
            args.input_root.resolve()
            if args.input_root is not None
            else (project_root / "data" / "poisoned" / attack).resolve()
        )
        created, failures, scanned = process_attack_root(
            attack=attack,
            input_root=root,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
        total_created += created
        total_failures += failures
        total_scanned += scanned

    print(
        f"\nFinished. Created={total_created}, "
        f"failed={total_failures}, scanned={total_scanned}"
    )
    return 1 if total_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
