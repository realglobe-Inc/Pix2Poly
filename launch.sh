#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

PIX2POLY_DIR="$SCRIPT_DIR"

# pix2poly ディレクトリをビルドコンテキストとして使用する。
# docker build -t pix2poly "$PIX2POLY_DIR"
mkdir -p "$PIX2POLY_DIR/data" "$PIX2POLY_DIR/checkpoints" "$PIX2POLY_DIR/output"

docker run -it --gpus all \
    -v "$SCRIPT_DIR/predict_png_shp.py:/app/predict_png_shp.py:ro" \
    -v "$SCRIPT_DIR/convert_predictions_to_shp.py:/app/convert_predictions_to_shp.py:ro" \
    -v "$SCRIPT_DIR/predict.sh:/app/predict.sh:ro" \
    -v "$PIX2POLY_DIR/data:/app/data" \
    -v "$PIX2POLY_DIR/checkpoints:/app/runs/Pix2Poly_whu_building_224_coco/logs/checkpoints:ro" \
    -v "$PIX2POLY_DIR/output:/app/output" \
    --shm-size=1g \
    pix2poly

# コンテナ内でビルド済みの環境を有効にする。
# conda activate pix2poly
