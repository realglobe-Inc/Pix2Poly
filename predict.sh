#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "使い方: bash $0 <オルソ画像> <TFW> <SAM3 Shapefile> <入力EPSG>" >&2
    exit 1
fi
ORTHO="$1"
TFW="$2"
SAM3_SHP="$3"
INPUT_EPSG="$4"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR"

python "$SCRIPT_DIR/predict_png_shp.py" \
    -e runs/Pix2Poly_whu_building_224_coco\
    -c epoch_499 \
    --img_path "$ORTHO" \
    --shp_path "$SAM3_SHP" \
    --tfw_path "$TFW" \
    --output output/pix2poly_predictions.json \
    --tile_size 224 \
    --batch_size 48


python "$SCRIPT_DIR/convert_predictions_to_shp.py" \
    --pred output/pix2poly_predictions.json \
    --out  output/predictions.shp \
    --tif  "$ORTHO" \
    --tfw  "$TFW" \
    --epsg "$INPUT_EPSG"
