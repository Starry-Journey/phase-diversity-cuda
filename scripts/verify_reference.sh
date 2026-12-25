#!/usr/bin/env bash
# Correctness gate, CPU part: C++ core vs the independent numpy reference.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${PD_BIN_DIR:-${ROOT}/build/cpu}"
RES="${PD_RESULTS_DIR:-${ROOT}/results}"

mkdir -p "${RES}"
python3 "${ROOT}/python/tools/verify_reference.py" \
  --pd-dump "${BIN}/pd_dump" \
  --pd-sim "${BIN}/pd_sim" \
  --pd-solve "${BIN}/pd_solve" \
  --config "${ROOT}/configs/screen_only.cfg" \
  --work-dir "${RES}/reference_work" \
  --report "${RES}/reference_check.json"
