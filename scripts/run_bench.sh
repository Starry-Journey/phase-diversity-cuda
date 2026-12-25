#!/usr/bin/env bash
# CPU baseline performance run: batch evaluation throughput over (threads x batch)
# plus an end-to-end solve on the main scenario problem.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${PD_BIN_DIR:-${ROOT}/build/cpu}"
DATA="${PD_DATA_DIR:-${ROOT}/data}"
RES="${PD_RESULTS_DIR:-${ROOT}/results}"
PROBLEM="${PD_BENCH_PROBLEM:-${DATA}/detector/problem_000}"
THREADS_LIST="${PD_THREADS_LIST:-1,2,4,16}"
BATCH_LIST="${PD_BATCH_LIST:-1,8,32,64,256}"
REPEATS="${PD_REPEATS:-5}"
WARMUP="${PD_WARMUP:-2}"
SOLVE_REPEATS="${PD_SOLVE_REPEATS:-3}"
SEED="${PD_SEED:-20261225}"

mkdir -p "${RES}/bench"
"${BIN}/pd_bench" --problem "${PROBLEM}" --out "${RES}/bench/cpu_baseline.json" \
  --threads-list "${THREADS_LIST}" --batch-list "${BATCH_LIST}" \
  --repeats "${REPEATS}" --warmup "${WARMUP}" \
  --solve 1 --solve-repeats "${SOLVE_REPEATS}" --seed "${SEED}"
