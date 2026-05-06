IMAGE ?= gnina-parallel:cu128
WORKDIR ?= $(CURDIR)
BENCH_RECORDS ?= 256
BENCH_DIR ?= tmp/benchmark
BENCH_LIGANDS ?= $(BENCH_DIR)/ligands_$(BENCH_RECORDS).sdf

.PHONY: build help dry-run run shell gnina-version benchmark-input benchmark-single benchmark-parallel benchmark

build:
	docker build -t $(IMAGE) .

help:
	docker run --rm $(IMAGE) --help

dry-run:
	docker run --rm --gpus all -v "$(WORKDIR)":/work $(IMAGE) --dry-run --workers 2 --cpus-per-worker 2

run:
	docker run --rm --gpus all -v "$(WORKDIR)":/work $(IMAGE)

shell:
	docker run --rm -it --gpus all -v "$(WORKDIR)":/work --entrypoint /bin/bash $(IMAGE)

gnina-version:
	docker run --rm --gpus all --entrypoint gnina $(IMAGE) --version

benchmark-input:
	docker run --rm -v "$(WORKDIR)":/work --entrypoint python $(IMAGE) \
		/work/scripts/make_sdf_subset.py \
		/work/qc-rl_unique.sdf \
		/work/$(BENCH_LIGANDS) \
		--records $(BENCH_RECORDS)

benchmark-single: benchmark-input
	docker run --rm --gpus all -v "$(WORKDIR)":/work $(IMAGE) \
		--ligands $(BENCH_LIGANDS) \
		--out $(BENCH_DIR)/out_w1_cpu16.sdf \
		--log $(BENCH_DIR)/log_w1_cpu16.txt \
		--work-dir $(BENCH_DIR)/work_w1_cpu16 \
		--workers 1 \
		--cpus-per-worker 16 \
		--run-report-csv $(BENCH_DIR)/report_w1_cpu16.csv \
		--no-summary-csv

benchmark-parallel: benchmark-input
	docker run --rm --gpus all -v "$(WORKDIR)":/work $(IMAGE) \
		--ligands $(BENCH_LIGANDS) \
		--out $(BENCH_DIR)/out_w4_cpu4.sdf \
		--log $(BENCH_DIR)/log_w4_cpu4.txt \
		--work-dir $(BENCH_DIR)/work_w4_cpu4 \
		--workers 4 \
		--cpus-per-worker 4 \
		--run-report-csv $(BENCH_DIR)/report_w4_cpu4.csv \
		--no-summary-csv

benchmark: benchmark-single benchmark-parallel
