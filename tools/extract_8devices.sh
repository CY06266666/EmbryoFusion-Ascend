#!/usr/bin/env bash
# Run from the repository root.
set -euo pipefail
if [[ "$#" -ne 4 ]]; then
  echo "Usage: $0 MANIFEST FRAME_ROOT MODEL_DIR OUT_DIR" >&2
  exit 2
fi
exec python -m embryo_fusion.ascend_parallel \
  --manifest "$1" --frame-root "$2" --model-dir "$3" --out-dir "$4" \
  --devices "${DEVICE_COUNT:-8}" --precision "${PRECISION:-fp32}" \
  --batch-size "${BATCH_SIZE:-16}" --frames "${FRAMES:-16}"
