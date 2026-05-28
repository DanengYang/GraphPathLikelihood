#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-dataGraphs}"
FIELDS="${FIELDS:-M_star,M_gas}"
DEVICE="${DEVICE:-auto}"
EPOCHS="${EPOCHS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
WINDOW_LAYERS="${WINDOW_LAYERS:-6}"
LR="${LR:-8e-5}"
MSTAR_LOWMASS_BOOST="${MSTAR_LOWMASS_BOOST:-0.0}"
MSTAR_HIGHMASS_WEIGHT="${MSTAR_HIGHMASS_WEIGHT:-1.0}"
LR_DECAY_EPOCH_1="${LR_DECAY_EPOCH_1:-400}"
LR_DECAY_EPOCH_2="${LR_DECAY_EPOCH_2:-750}"
LR_DECAY_GAMMA="${LR_DECAY_GAMMA:-0.5}"
PLOT_ONLY="${PLOT_ONLY:-1}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-checkpoints/gplm.pt}"

TRANSPORT_DIR="${TRANSPORT_DIR:-outputs/painted_transport}"
GPLM_DIR="${GPLM_DIR:-outputs/painted_gplm}"
PARITY_CSV="${PARITY_CSV:-outputs/parity_metrics.csv}"
PARITY_PREFIX="${PARITY_PREFIX:-outputs/parity}"
RESIDUAL_PNG="${RESIDUAL_PNG:-outputs/residuals_by_redshift_merged.png}"

if [[ -x "decompress_data_graphs.sh" ]]; then
  bash decompress_data_graphs.sh "${DATA_ROOT}"
fi

python scripts/make_splits.py --data-root "${DATA_ROOT}" --out-dir .
python scripts/apply_baselines.py --target-list test_graphs.txt --fields "${FIELDS}" --transport-dir "${TRANSPORT_DIR}" --diffstar-json ""

if [[ "${PLOT_ONLY}" != "1" ]]; then
  python scripts/train.py \
    --train-list train_paths.txt \
    --diffstar-json "" \
    --out "${CHECKPOINT_PATH}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --window-layers "${WINDOW_LAYERS}" \
    --lr "${LR}" \
    --mstar-lowmass-boost "${MSTAR_LOWMASS_BOOST}" \
    --mstar-highmass-weight "${MSTAR_HIGHMASS_WEIGHT}" \
    --lr-decay-epoch-1 "${LR_DECAY_EPOCH_1}" \
    --lr-decay-epoch-2 "${LR_DECAY_EPOCH_2}" \
    --lr-decay-gamma "${LR_DECAY_GAMMA}" \
    --device "${DEVICE}"
fi

python scripts/apply.py --checkpoint "${CHECKPOINT_PATH}" --target-list test_graphs.txt --out-dir "${GPLM_DIR}" --device "${DEVICE}"

python scripts/plot_parity.py \
  --truth-list test_graphs.txt \
  --fields "${FIELDS}" \
  --out-csv "${PARITY_CSV}" \
  --out-prefix "${PARITY_PREFIX}" \
  --model "transport:${TRANSPORT_DIR}:_transport.json" \
  --model "gplm:${GPLM_DIR}:_gplm.json"

python scripts/plot_residuals_by_redshift_merged.py \
  --truth-list test_graphs.txt \
  --transport-dir "${TRANSPORT_DIR}" \
  --pred-dir "${GPLM_DIR}" \
  --transport-suffix "_transport.json" \
  --pred-suffix "_gplm.json" \
  --out "${RESIDUAL_PNG}"
