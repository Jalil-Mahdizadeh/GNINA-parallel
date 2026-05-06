# GNINA Parallel Runner

This project runs GNINA over a multi-ligand SDF by splitting the ligand file into
balanced chunks, docking those chunks in parallel, then merging the SDF and log
outputs back in chunk order.

The Docker image is the supported runtime. It uses CUDA 12.8, cuDNN 9, Python,
RDKit, pandas, and the upstream prebuilt GNINA CUDA 12.8 binary. GNINA is not
compiled from source.

## Current Project Logic

Input files:

- `data/rec.pdb`: receptor used with `-r`
- `data/lig.sdf`: co-crystal ligand used with `--autobox_ligand`
- `qc-rl_unique.sdf`: ligand library to dock

Runtime flow:

1. Count SDF records in the ligand library.
2. Split the ligand library into `tmp/ligands_chunk_*.sdf`.
3. Run one GNINA process per chunk with distinct seeds.
4. Write per-chunk GNINA logs, stdout, and stderr into `tmp/`.
5. Write per-chunk timing and output counts to `tmp/run_report.csv`.
6. Merge docked poses into `docked_out.sdf`.
7. Merge logs into `log.txt`.
8. Parse the merged SDF with RDKit and write `docked_scores.csv` with pandas.

## Build

Docker with NVIDIA Container Toolkit is required for GPU docking.

```bash
docker build -t gnina-parallel:cu128 .
```

The Dockerfile pins:

- Base image: `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04`
- GNINA release: `v1.3.2`
- GNINA asset: `gnina.1.3.2.cuda12.8`
- GNINA SHA256: `714ef2928a22c7b20680ccfeade3c2a652a4e452a1f64343da541434528ed9cd`

## Run

Run from the project directory so the container can mount the input files and
write outputs back to the same folder.

```bash
docker run --rm --gpus all -v "$PWD":/work gnina-parallel:cu128
```

Equivalent Make target:

```bash
make run
```

Dry-run command generation without launching GNINA:

```bash
docker run --rm --gpus all -v "$PWD":/work gnina-parallel:cu128 --dry-run --workers 2 --cpus-per-worker 2
```

## Common Options

```bash
docker run --rm --gpus all -v "$PWD":/work gnina-parallel:cu128 \
  --receptor data/rec.pdb \
  --autobox-ligand data/lig.sdf \
  --ligands qc-rl_unique.sdf \
  --out docked_out.sdf \
  --log log.txt \
  --summary-csv docked_scores.csv \
  --run-report-csv tmp/run_report.csv \
  --work-dir tmp \
  --workers 4 \
  --cpus-per-worker 4 \
  --exhaustiveness 8 \
  --num-modes 1
```

Additional GNINA flags can be passed with shell-style quoting:

```bash
docker run --rm --gpus all -v "$PWD":/work gnina-parallel:cu128 \
  --extra-gnina-args "--cnn_scoring rescore"
```

Use `--no-summary-csv` to skip RDKit/pandas parsing if you only need the merged
SDF and logs.

## Benchmark Helpers

Create the 256-ligand benchmark subset used below:

```bash
docker run --rm -v "$PWD":/work --entrypoint python gnina-parallel:cu128 \
  /work/scripts/make_sdf_subset.py \
  /work/qc-rl_unique.sdf \
  /work/tmp/benchmark/ligands_256.sdf \
  --records 256
```

The Makefile also includes benchmark targets:

```bash
make benchmark-input
make benchmark-single
make benchmark-parallel
make benchmark
```

## Performance Tuning

Defaults are chosen for high-throughput docking on a multi-core workstation:

- `--cpus-per-worker` defaults to 4 when at least 4 CPUs are visible.
- `--workers` defaults to `total_cpus / cpus_per_worker`, capped at 8 and at
  the number of ligands.
- `--total-cpus` defaults to the CPU affinity visible inside the container.
- `--run-report-csv` defaults to `<work-dir>/run_report.csv`.

For one GPU, start with `--workers 2 --cpus-per-worker 8` or
`--workers 4 --cpus-per-worker 4`, then watch GPU memory and utilization with
`nvidia-smi`. If GPU memory is full or utilization oscillates heavily, reduce
`--workers`. If the GPU is underused and CPU is not saturated, increase
`--workers`.

For maximum reproducibility, keep `--base-seed` fixed. Each chunk uses
`base_seed + chunk_index`.

## Performance Report

The following benchmark was measured on 2026-05-06 using the rebuilt local
Docker image `gnina-parallel:cu128` on this workstation:

- OS/runtime: Windows 11 Pro, Docker Desktop 4.71.0, Linux containers
- CPU visible to container: 16 logical CPUs
- Host CPU: Intel Core Ultra 9 285H
- GPU: NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU, 8 GB VRAM
- NVIDIA driver: 581.95
- Input: first 256 records from `qc-rl_unique.sdf`; the full bundled library
  contains 9,928 SDF records
- Receptor/autobox ligand: `data/rec.pdb` and `data/lig.sdf`
- GNINA options: default `--exhaustiveness 8`, `--num-modes 1`,
  `--base-seed 19830723`
- CSV summary disabled with `--no-summary-csv` to focus the measurement on
  docking, chunk merging, and log merging

Each parallel-wrapper run in the table used the same total CPU budget:
`workers * cpus-per-worker = 16`. Every output SDF contained the expected 256
docked records.

| Workers | CPUs per worker | Wall time | Throughput | Speedup vs 1 worker |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 629.22 s | 24.4 ligands/min | 1.00x |
| 2 | 8 | 278.97 s | 55.1 ligands/min | 2.26x |
| 4 | 4 | 274.18 s | 56.0 ligands/min | 2.29x |
| 8 | 2 | 315.52 s | 48.7 ligands/min | 1.99x |
| 16 | 1 | 374.27 s | 41.0 ligands/min | 1.68x |

The best measured setting was `--workers 4 --cpus-per-worker 4`, which
completed the 256-ligand benchmark 2.29x faster than a single GNINA process
using all 16 visible CPUs. Two workers was almost tied with four workers, while
8 and 16 workers slowed down from additional process and GPU contention.

### Why the Speedup Is Not 4x

The parallel runner starts multiple GNINA processes, but all of those processes
share the same GPU. A 4x speedup would require the single-process run to leave
most of the GPU idle, or four independent GPUs/resources to run four jobs in
isolation. That was not the case in this benchmark.

Two checks were added to rule out wrapper overhead and CPU-thread underuse:

| Check | Wall time | Result |
| --- | ---: | --- |
| Direct GNINA, no wrapper, `--cpu 16` | 612.13 s | Close to wrapper 1-worker timing |
| Wrapper, 1 worker, `--cpu 16` | 629.22 s | Baseline for speedup table |
| Wrapper, 1 worker, `--cpu 4` | 616.61 s | More CPU threads did not improve one GNINA process |

The 4-worker run also had balanced chunks: each chunk processed 64 input records
and finished in 264.3-272.7 seconds. That rules out chunk imbalance as the main
limit. The measured bottleneck is shared-GPU contention inside GNINA, not Python
wrapper serialization.

## Outputs

- `docked_out.sdf`: merged GNINA docked poses
- `docked_scores.csv`: tabular summary of SDF properties parsed by RDKit
- `log.txt`: merged per-chunk GNINA logs, stdout, and stderr
- `tmp/commands.txt`: exact GNINA commands used for each chunk
- `tmp/run_report.csv`: per-chunk timing, input/output count, and throughput
- `tmp/ligands_chunk_*.sdf`: chunked input SDF files
- `tmp/docked_chunk_*.sdf`: per-chunk GNINA outputs

Generated outputs are ignored by Git.

## Notes

- The image intentionally downloads the official GNINA binary instead of
  compiling GNINA from source.
- The upstream GNINA `v1.3.2` release notes state that the release build
  requires cuDNN 9 and that the CUDA 12.8 binary is needed for the latest cards.
- The current directory is not initialized as a Git repository. Initialize or
  add this folder to your intended repository before committing.
