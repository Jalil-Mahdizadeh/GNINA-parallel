#!/usr/bin/env python3
"""Write the first N records from a multi-record SDF file."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def write_sdf_subset(input_path: Path, output_path: Path, records: int) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with input_path.open("r", encoding="utf-8", errors="replace", newline="") as src:
        with output_path.open("w", encoding="utf-8", newline="") as dst:
            for line in src:
                dst.write(line)
                if line.strip() == "$$$$":
                    written += 1
                    if written >= records:
                        break
    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a smaller SDF by copying the first N records."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--records", type=positive_int, default=256)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    written = write_sdf_subset(args.input, args.output, args.records)
    if written != args.records:
        raise ValueError(
            f"requested {args.records} records from {args.input}, but only found {written}"
        )
    print(f"Wrote {written} SDF records -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
