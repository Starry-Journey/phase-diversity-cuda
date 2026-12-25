#!/usr/bin/env bash
# One command: solve every problem directory and write one JSON per problem.
# Failed problems keep their diagnostics and are reported at the end; the exit
# code is non-zero when at least one problem failed.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${PD_BIN_DIR:-${ROOT}/build/cpu}"
DATA="${PD_DATA_DIR:-${ROOT}/data}"
RES="${PD_RESULTS_DIR:-${ROOT}/results}"
CONFIG="${PD_SOLVE_CONFIG:-${ROOT}/configs/baseline_cpu.cfg}"
THREADS="${PD_THREADS:-0}"

if [[ ! -x "${BIN}/pd_solve" ]]; then
  echo "run_solve: ${BIN}/pd_solve not found; run scripts/build_cpu.sh first" >&2
  exit 1
fi

mkdir -p "${RES}/solve"
shopt -s nullglob
failed=0
solved=0
for dataset_dir in "${DATA}"/*/; do
  dataset="$(basename "${dataset_dir}")"
  for problem in "${dataset_dir}"problem_*; do
    id="$(basename "${problem}")"
    out="${RES}/solve/${dataset}_${id}.json"
    if "${BIN}/pd_solve" --problem "${problem}" --config "${CONFIG}" \
        --threads "${THREADS}" --out "${out}" --verify-hashes; then
      solved=$((solved + 1))
    else
      failed=$((failed + 1))
      echo "run_solve: FAILED ${dataset}/${id} (see ${out} and stderr)" >&2
    fi
  done
done

echo "run_solve: solved ${solved} problem(s), ${failed} failure(s) -> ${RES}/solve"
[[ "${failed}" -eq 0 ]]
