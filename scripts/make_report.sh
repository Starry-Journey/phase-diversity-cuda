#!/usr/bin/env bash
# One command: build the four result tables and three figures from JSON only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RES="${PD_RESULTS_DIR:-${ROOT}/results}"

python3 "${ROOT}/python/tools/make_report.py" \
  --reference "${RES}/reference_check.json" \
  --solve-dir "${RES}/solve" \
  --bench-dir "${RES}/bench" \
  --ablation "${RES}/ablation.json" \
  --gates "${ROOT}/configs/quality_gates.json" \
  --out-dir "${RES}/report"
