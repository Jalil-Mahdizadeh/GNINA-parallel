#!/usr/bin/env python3
"""
Run GNINA over a multi-ligand SDF by splitting the input into chunks and docking
those chunks in parallel.

The defaults preserve the original project layout:
  receptor:        ./data/rec.pdb
  autobox ligand:  ./data/lig.sdf
  ligand library:  qc-rl_unique.sdf
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence


DEFAULT_RECEPTOR = Path("./data/rec.pdb")
DEFAULT_AUTOBOX_LIGAND = Path("./data/lig.sdf")
DEFAULT_LIGANDS = Path("qc-rl_unique.sdf")
DEFAULT_DOCKED_OUT = Path("docked_out.sdf")
DEFAULT_LOG_FILE = Path("log.txt")
DEFAULT_SUMMARY_CSV = Path("docked_scores.csv")
DEFAULT_WORK_DIR = Path("./tmp")


@dataclass(frozen=True)
class ChunkPaths:
    index: int
    input_sdf: Path
    output_sdf: Path
    gnina_log: Path
    stdout_log: Path
    stderr_log: Path


@dataclass(frozen=True)
class ChunkResult:
    index: int
    input_sdf: Path
    output_sdf: Path
    input_records: int
    output_records: int
    input_bytes: int
    output_bytes: int
    elapsed_seconds: float


@dataclass(frozen=True)
class RuntimeLayout:
    workers: int
    cpus_per_worker: int
    total_cpus: int
    total_records: int


@dataclass(frozen=True)
class GninaConfig:
    gnina: str
    receptor: Path
    autobox_ligand: Path
    num_modes: int
    exhaustiveness: int
    base_seed: int
    extra_args: tuple[str, ...]


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative integer, got {value!r}"
        ) from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative integer, got {value!r}"
        )
    return parsed


def available_cpu_count() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


def which_or_die(exe: str) -> str:
    path = shutil.which(exe)
    if not path:
        raise FileNotFoundError(
            f"Could not find {exe!r} on PATH. Run inside the Docker image or add "
            "the GNINA binary to PATH."
        )
    return path


def validate_input_paths(paths: Sequence[tuple[str, Path]]) -> None:
    missing = [f"{label}: {path}" for label, path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input file(s):\n  " + "\n  ".join(missing))


def iter_sdf_records(sdf_path: Path) -> Iterator[str]:
    """
    Yield SDF records, ending each record with the "$$$$" delimiter.

    The splitter treats only a line containing "$$$$" as a delimiter. This avoids
    accidental splits when a property value merely contains those characters.
    """
    record: list[str] = []
    with sdf_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for line in handle:
            record.append(line)
            if line.strip() == "$$$$":
                yield "".join(record)
                record.clear()

    if any(line.strip() for line in record):
        if record and not record[-1].endswith("\n"):
            record[-1] += "\n"
        record.append("$$$$\n")
        yield "".join(record)


def count_sdf_records(sdf_path: Path) -> int:
    return sum(1 for _ in iter_sdf_records(sdf_path))


def clean_known_work_files(work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    patterns = (
        "ligands_chunk_*.sdf",
        "docked_chunk_*.sdf",
        "log_chunk_*.txt",
        "stdout_chunk_*.txt",
        "stderr_chunk_*.txt",
        "commands.txt",
        "run_report.csv",
        "docked_merged_tmp.sdf",
    )
    for pattern in patterns:
        for path in work_dir.glob(pattern):
            if path.is_file():
                path.unlink()


def select_runtime_layout(
    total_records: int,
    requested_workers: int | None,
    requested_cpus_per_worker: int | None,
    requested_total_cpus: int | None,
) -> RuntimeLayout:
    total_cpus = requested_total_cpus or available_cpu_count()

    if requested_workers is None and requested_cpus_per_worker is None:
        cpus_per_worker = 4 if total_cpus >= 4 else 1
        workers = max(1, total_cpus // cpus_per_worker)
        workers = min(workers, 8)
    elif requested_workers is None:
        cpus_per_worker = requested_cpus_per_worker or 1
        workers = max(1, total_cpus // cpus_per_worker)
        workers = min(workers, 32)
    elif requested_cpus_per_worker is None:
        workers = requested_workers
        cpus_per_worker = max(1, total_cpus // workers)
    else:
        workers = requested_workers
        cpus_per_worker = requested_cpus_per_worker

    workers = max(1, min(workers, total_records))
    cpus_per_worker = max(1, cpus_per_worker)

    return RuntimeLayout(
        workers=workers,
        cpus_per_worker=cpus_per_worker,
        total_cpus=total_cpus,
        total_records=total_records,
    )


def write_chunk_files(
    ligands_path: Path,
    work_dir: Path,
    layout: RuntimeLayout,
) -> list[ChunkPaths]:
    records_per_chunk = max(1, math.ceil(layout.total_records / layout.workers))
    chunks: list[ChunkPaths] = []

    current_handle = None
    try:
        for record_index, record in enumerate(iter_sdf_records(ligands_path)):
            chunk_index = record_index // records_per_chunk
            if chunk_index >= layout.workers:
                chunk_index = layout.workers - 1

            if len(chunks) <= chunk_index:
                if current_handle is not None:
                    current_handle.close()
                chunk = ChunkPaths(
                    index=chunk_index,
                    input_sdf=work_dir / f"ligands_chunk_{chunk_index:03d}.sdf",
                    output_sdf=work_dir / f"docked_chunk_{chunk_index:03d}.sdf",
                    gnina_log=work_dir / f"log_chunk_{chunk_index:03d}.txt",
                    stdout_log=work_dir / f"stdout_chunk_{chunk_index:03d}.txt",
                    stderr_log=work_dir / f"stderr_chunk_{chunk_index:03d}.txt",
                )
                chunks.append(chunk)
                current_handle = chunk.input_sdf.open("w", encoding="utf-8")

            if current_handle is None:
                raise RuntimeError("internal error: chunk file was not opened")
            current_handle.write(record)
    finally:
        if current_handle is not None:
            current_handle.close()

    return chunks


def build_gnina_command(
    config: GninaConfig,
    chunk: ChunkPaths,
    cpus_per_worker: int,
) -> list[str]:
    return [
        config.gnina,
        "-r",
        str(config.receptor),
        "-l",
        str(chunk.input_sdf),
        "--autobox_ligand",
        str(config.autobox_ligand),
        "-o",
        str(chunk.output_sdf),
        "--log",
        str(chunk.gnina_log),
        "--num_modes",
        str(config.num_modes),
        "--seed",
        str(config.base_seed + chunk.index),
        "--exhaustiveness",
        str(config.exhaustiveness),
        "--cpu",
        str(cpus_per_worker),
        *config.extra_args,
    ]


def shell_join(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def tail_text(path: Path, max_chars: int = 4000) -> str:
    if not path.exists() or path.stat().st_size == 0:
        return ""
    data = path.read_bytes()
    text = data[-max_chars:].decode("utf-8", errors="replace")
    if len(data) > max_chars:
        return "...truncated...\n" + text
    return text


def run_gnina_chunk(
    config: GninaConfig,
    chunk: ChunkPaths,
    cpus_per_worker: int,
) -> ChunkResult:
    command = build_gnina_command(config, chunk, cpus_per_worker)
    input_records = count_sdf_records(chunk.input_sdf)
    input_bytes = chunk.input_sdf.stat().st_size
    start = time.time()
    with chunk.stdout_log.open("w", encoding="utf-8") as stdout_handle, chunk.stderr_log.open(
        "w", encoding="utf-8"
    ) as stderr_handle:
        proc = subprocess.run(
            command,
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
            check=False,
        )
    elapsed_seconds = time.time() - start

    if proc.returncode != 0:
        stdout_tail = tail_text(chunk.stdout_log)
        stderr_tail = tail_text(chunk.stderr_log)
        raise RuntimeError(
            f"[chunk {chunk.index:03d}] GNINA failed with return code {proc.returncode}\n"
            f"Command: {shell_join(command)}\n"
            f"STDOUT tail:\n{stdout_tail or '(empty)'}\n"
            f"STDERR tail:\n{stderr_tail or '(empty)'}"
        )

    if not chunk.output_sdf.exists() or chunk.output_sdf.stat().st_size == 0:
        raise RuntimeError(
            f"[chunk {chunk.index:03d}] GNINA finished successfully but did not "
            f"write a non-empty output file: {chunk.output_sdf}"
        )

    return ChunkResult(
        index=chunk.index,
        input_sdf=chunk.input_sdf,
        output_sdf=chunk.output_sdf,
        input_records=input_records,
        output_records=count_sdf_records(chunk.output_sdf),
        input_bytes=input_bytes,
        output_bytes=chunk.output_sdf.stat().st_size,
        elapsed_seconds=elapsed_seconds,
    )


def copy_file_stream(src: Path, dst_handle) -> bool:
    wrote_any = False
    last_byte = b""
    with src.open("rb") as src_handle:
        while True:
            data = src_handle.read(1024 * 1024)
            if not data:
                break
            dst_handle.write(data)
            wrote_any = True
            last_byte = data[-1:]
    if wrote_any and last_byte != b"\n":
        dst_handle.write(b"\n")
    return wrote_any


def merge_docked_outputs(chunks: Sequence[ChunkPaths], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as out_handle:
        for chunk in chunks:
            if chunk.output_sdf.exists() and chunk.output_sdf.stat().st_size > 0:
                copy_file_stream(chunk.output_sdf, out_handle)


def merge_logs(chunks: Sequence[ChunkPaths], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as out_handle:
        for chunk in chunks:
            out_handle.write(f"\n{'=' * 80}\n")
            out_handle.write(f"CHUNK {chunk.index:03d}\n")
            out_handle.write(f"{'=' * 80}\n")

            for label, path in (
                ("GNINA LOG", chunk.gnina_log),
                ("STDOUT", chunk.stdout_log),
                ("STDERR", chunk.stderr_log),
            ):
                out_handle.write(f"\n--- {label}: {path.name} ---\n")
                if path.exists() and path.stat().st_size > 0:
                    out_handle.write(path.read_text(encoding="utf-8", errors="replace"))
                    if not out_handle.tell() == 0:
                        out_handle.write("\n")
                else:
                    out_handle.write("(empty)\n")


def write_commands_file(
    chunks: Sequence[ChunkPaths],
    config: GninaConfig,
    cpus_per_worker: int,
    commands_path: Path,
) -> None:
    with commands_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(shell_join(build_gnina_command(config, chunk, cpus_per_worker)))
            handle.write("\n")


def write_run_report_csv(results: Sequence[ChunkResult], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "chunk_index",
                "input_records",
                "output_records",
                "elapsed_seconds",
                "ligands_per_minute",
                "input_bytes",
                "output_bytes",
                "input_sdf",
                "output_sdf",
            ],
        )
        writer.writeheader()
        for result in sorted(results, key=lambda item: item.index):
            ligands_per_minute = 0.0
            if result.elapsed_seconds > 0:
                ligands_per_minute = result.output_records / (result.elapsed_seconds / 60)
            writer.writerow(
                {
                    "chunk_index": result.index,
                    "input_records": result.input_records,
                    "output_records": result.output_records,
                    "elapsed_seconds": f"{result.elapsed_seconds:.3f}",
                    "ligands_per_minute": f"{ligands_per_minute:.3f}",
                    "input_bytes": result.input_bytes,
                    "output_bytes": result.output_bytes,
                    "input_sdf": result.input_sdf,
                    "output_sdf": result.output_sdf,
                }
            )


def write_score_summary(sdf_path: Path, csv_path: Path) -> None:
    try:
        import pandas as pd
        from rdkit import Chem
    except ImportError as exc:
        print(
            f"Skipping score summary because pandas/RDKit is unavailable: {exc}",
            file=sys.stderr,
        )
        return

    rows: list[dict[str, object]] = []
    supplier = Chem.SDMolSupplier(str(sdf_path), sanitize=False, removeHs=False)
    for pose_index, mol in enumerate(supplier):
        row: dict[str, object] = {"pose_index": pose_index, "parse_ok": mol is not None}
        if mol is not None:
            row["name"] = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
            for prop_name in mol.GetPropNames():
                row[prop_name] = mol.GetProp(prop_name)
        rows.append(row)

    if not rows:
        print(f"Skipping score summary because {sdf_path} contains no molecules")
        return

    preferred_order = [
        "pose_index",
        "parse_ok",
        "name",
        "minimizedAffinity",
        "CNNscore",
        "CNNaffinity",
        "CNN_VS",
        "CNNscoreVariability",
        "CNNaffinityVariability",
    ]
    df = pd.DataFrame(rows)
    ordered_columns = [column for column in preferred_order if column in df.columns]
    ordered_columns.extend(column for column in df.columns if column not in ordered_columns)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.loc[:, ordered_columns].to_csv(csv_path, index=False)


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GNINA in parallel over chunks of a multi-ligand SDF."
    )
    parser.add_argument("--receptor", type=Path, default=DEFAULT_RECEPTOR)
    parser.add_argument("--ligands", type=Path, default=DEFAULT_LIGANDS)
    parser.add_argument("--autobox-ligand", type=Path, default=DEFAULT_AUTOBOX_LIGAND)
    parser.add_argument("--out", type=Path, default=DEFAULT_DOCKED_OUT)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_FILE)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument(
        "--run-report-csv",
        type=Path,
        default=None,
        help="Write per-chunk timing and output-count report CSV. Defaults to "
        "<work-dir>/run_report.csv.",
    )
    parser.add_argument(
        "--no-summary-csv",
        dest="summary_csv",
        action="store_const",
        const=None,
        help="Disable RDKit/pandas CSV summary generation.",
    )
    parser.add_argument(
        "--no-run-report-csv",
        action="store_true",
        help="Disable per-chunk timing report generation.",
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--gnina", default="gnina", help="GNINA executable name or path.")
    parser.add_argument("--num-modes", type=positive_int, default=1)
    parser.add_argument("--exhaustiveness", type=positive_int, default=8)
    parser.add_argument("--base-seed", type=nonnegative_int, default=19830723)
    parser.add_argument("--workers", type=positive_int, default=None)
    parser.add_argument("--cpus-per-worker", type=positive_int, default=None)
    parser.add_argument("--total-cpus", type=positive_int, default=None)
    parser.add_argument(
        "--extra-gnina-args",
        default="",
        help="Additional GNINA arguments, parsed with shell-style quoting.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare chunk files and commands.txt, but do not launch GNINA.",
    )
    parser.add_argument(
        "--no-clean-work-dir",
        dest="clean_work_dir",
        action="store_false",
        help="Do not remove previous chunk/log files from the work directory first.",
    )
    parser.set_defaults(clean_work_dir=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    start = time.time()

    validate_input_paths(
        (
            ("receptor", args.receptor),
            ("autobox ligand", args.autobox_ligand),
            ("ligands", args.ligands),
        )
    )

    gnina_exe = args.gnina if args.dry_run else which_or_die(args.gnina)
    extra_args = tuple(shlex.split(args.extra_gnina_args))
    if args.extra_gnina_args and not extra_args:
        raise ValueError("--extra-gnina-args was provided but parsed to no arguments")

    total_records = count_sdf_records(args.ligands)
    if total_records < 1:
        raise ValueError(f"No SDF records found in {args.ligands}")

    layout = select_runtime_layout(
        total_records=total_records,
        requested_workers=args.workers,
        requested_cpus_per_worker=args.cpus_per_worker,
        requested_total_cpus=args.total_cpus,
    )

    if layout.workers * layout.cpus_per_worker > layout.total_cpus:
        print(
            "Warning: workers * cpus-per-worker exceeds total-cpus "
            f"({layout.workers} * {layout.cpus_per_worker} > {layout.total_cpus}).",
            file=sys.stderr,
        )

    if args.clean_work_dir:
        clean_known_work_files(args.work_dir)
    else:
        args.work_dir.mkdir(parents=True, exist_ok=True)

    chunks = write_chunk_files(args.ligands, args.work_dir, layout)
    config = GninaConfig(
        gnina=gnina_exe,
        receptor=args.receptor,
        autobox_ligand=args.autobox_ligand,
        num_modes=args.num_modes,
        exhaustiveness=args.exhaustiveness,
        base_seed=args.base_seed,
        extra_args=extra_args,
    )
    write_commands_file(
        chunks,
        config,
        layout.cpus_per_worker,
        args.work_dir / "commands.txt",
    )

    print(f"Found {layout.total_records} ligands in: {args.ligands}")
    print(
        f"Running {layout.workers} GNINA job(s), each with --cpu "
        f"{layout.cpus_per_worker}"
    )
    print(f"Total CPU budget: {layout.total_cpus}")
    print(f"Work dir: {args.work_dir.resolve()}")

    if args.dry_run:
        print(f"Dry run complete. Commands written to {args.work_dir / 'commands.txt'}")
        return 0

    failures: list[str] = []
    results: list[ChunkResult] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=layout.workers) as executor:
        futures = {
            executor.submit(run_gnina_chunk, config, chunk, layout.cpus_per_worker): chunk
            for chunk in chunks
        }
        for future in as_completed(futures):
            chunk = futures[future]
            try:
                result = future.result()
                results.append(result)
                completed += 1
                print(
                    f"[{completed}/{len(chunks)}] chunk {chunk.index:03d} done "
                    f"in {result.elapsed_seconds:.1f}s "
                    f"({result.output_records}/{result.input_records} records)"
                )
            except Exception as exc:  # noqa: BLE001 - keep all chunk failures visible.
                failures.append(str(exc))
                print(str(exc), file=sys.stderr)

    merge_logs(chunks, args.log)
    print(f"Merged log -> {args.log}")

    if failures:
        raise RuntimeError(
            f"{len(failures)} chunk(s) failed. See {args.log} and chunk logs in "
            f"{args.work_dir}/"
        )

    run_report_csv = None
    if not args.no_run_report_csv:
        run_report_csv = args.run_report_csv or (args.work_dir / "run_report.csv")
        write_run_report_csv(results, run_report_csv)
        print(f"Wrote run report -> {run_report_csv}")

    merge_docked_outputs(chunks, args.out)
    print(f"Merged docked output -> {args.out}")

    if args.summary_csv is not None:
        write_score_summary(args.out, args.summary_csv)
        print(f"Wrote score summary -> {args.summary_csv}")

    elapsed_minutes = (time.time() - start) / 60
    print(f"runtime: {elapsed_minutes:.2f} minutes")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
