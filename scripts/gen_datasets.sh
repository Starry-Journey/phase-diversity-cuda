#!/usr/bin/env bash
# One command: generate the fixed synthetic datasets (ideal / detector / stress / legacy45).
#   PD_PROBLEMS  problems per set        (default 20)
#   PD_SEED      dataset seed            (default 20261225)
#   PD_IMG_SIZE  image size              (default 256, the main scenario)
#   PD_DATA_DIR  output directory        (default <repo>/data)
#   PD_BIN_DIR   binary directory        (default <repo>/build/cpu)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${PD_BIN_DIR:-${ROOT}/build/cpu}"
OUT="${PD_DATA_DIR:-${ROOT}/data}"
PROBLEMS="${PD_PROBLEMS:-20}"
SEED="${PD_SEED:-20261225}"
IMG_SIZE="${PD_IMG_SIZE:-256}"

if [[ ! -x "${BIN}/pd_sim" ]]; then
  echo "gen_datasets: ${BIN}/pd_sim not found; run scripts/build_cpu.sh first" >&2
  exit 1
fi

mkdir -p "${OUT}"
for preset in ideal detector stress; do
  "${BIN}/pd_sim" --out "${OUT}/${preset}" --dataset "${preset}" --preset "${preset}" \
    --problems "${PROBLEMS}" --seed "${SEED}" --img-size "${IMG_SIZE}"
done
"${BIN}/pd_sim" --out "${OUT}/legacy45" --dataset legacy45 --preset legacy45 \
  --problems 1 --seed "${SEED}" --img-size "${IMG_SIZE}"

echo "gen_datasets: wrote ${OUT} (seed ${SEED}, ${PROBLEMS} problems per set, ${IMG_SIZE}x${IMG_SIZE})"
