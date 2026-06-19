#!/usr/bin/env bash
set -euo pipefail

# Accept arguments, fall back to defaults for local runs
DATA_DIR="${1:-./dataset}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"

# Ensure output directory exists
mkdir -p "$(dirname "$OUTPUT_PATH")"

# Run forecasting utility
python3 src/predict.py --data-dir "$DATA_DIR" --model "$MODEL_PATH" --output "$OUTPUT_PATH"
