#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-dataGraphs}"
FIELDS="${FIELDS:-M_star,M_gas}"
DEVICE="${DEVICE:-auto}"
SEED="${SEED:-1234}"

OUTPUT_ROOT="${OUTPUT_ROOT:-outputs_diffusion}"
TRANSPORT_DIR="${TRANSPORT_DIR:-${OUTPUT_ROOT}/painted_transport}"
GPLM_DIR="${GPLM_DIR:-${OUTPUT_ROOT}/painted_gplm}"
CHECKPOINT="${CHECKPOINT:-checkpoints/gplm.pt}"
FAN_PNG="${FAN_PNG:-outputs/residual_trajectory_fan.png}"
FAN_CSV="${FAN_CSV:-outputs/residual_trajectory_fan.csv}"
MEAN_DIR="${MEAN_DIR:-outputs/painted_gplm}"

mkdir -p "${OUTPUT_ROOT}"

if [[ -x "decompress_data_graphs.sh" ]]; then
  bash decompress_data_graphs.sh "${DATA_ROOT}"
fi

python scripts/make_splits.py --data-root "${DATA_ROOT}" --out-dir .

python scripts/apply_stochastic.py \
  --checkpoint "${CHECKPOINT}" \
  --target-list test_graphs.txt \
  --out-dir "${GPLM_DIR}" \
  --device "${DEVICE}" \
  --seed "${SEED}"

python scripts/plot_residual_trajectory_fan.py \
  --truth-list test_graphs.txt \
  --mean-dir "${MEAN_DIR}" \
  --sampled-dir "${GPLM_DIR}" \
  --out "${FAN_PNG}" \
  --out-csv "${FAN_CSV}"
