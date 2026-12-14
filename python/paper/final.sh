#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cmd=(python -u -m python.paper.benchmark --eda enhanced --config C28 --instance-seed 1)
case "${1:-check}" in
  smoke)
    maps=code/ar_uav-uatr_ma_v1.0/map_ini
    exec "${cmd[@]}" --workers 2 --seeds 1 --seconds 12 --output python/runs/smoke-C28 \
      --maps "$maps/map_30_1.txt" "$maps/map_60_1.txt"
    ;;
  check|run) ;;
  *) echo "Usage: bash python/paper/final.sh [check|smoke|run]" >&2; exit 2 ;;
esac
ref=python/runs/baselines-scaled
if [[ ! -f "$ref/plan.json" ]]; then
  ref=python/runs/transfer/UATR-scaled-results/baselines-scaled
fi
cmd+=(--workers "${WORKERS:-14}" --seeds 1 2 3 4 5 --reference "$ref" --output python/runs/eda-enhanced-C28)
if [[ "${1:-check}" == check ]]; then cmd+=(--dry-run); fi
exec "${cmd[@]}"
