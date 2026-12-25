#!/usr/bin/env bash
# Full CPU baseline reproduction: build -> data -> reference check -> solve ->
# bench -> report.  Every step is a separate script so each one can be re-run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

"${ROOT}/scripts/build_cpu.sh"
"${ROOT}/scripts/gen_datasets.sh"
"${ROOT}/scripts/verify_reference.sh"
"${ROOT}/scripts/run_solve.sh"
"${ROOT}/scripts/run_bench.sh"
"${ROOT}/scripts/make_report.sh"

echo "run_all: done, see results/report/tables.md"
