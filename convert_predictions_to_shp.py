"""
Pix2Poly の推論出力 JSON（COCO形式）を Shapefile (.shp) に変換するスクリプト。
--tif / --tfw を指定すると、ワールドファイル(tfw)に基づいて
位置・サイズを調整（ジオリファレンス）した Shapefile を出力する。

使い方（ピクセル座標のまま出力）:
    python scripts/convert_predictions_to_shp.py \
        --pred  runs/<exp>/predictions_xxx.json \
        --out   output/predictions.shp

使い方（tif + tfw で位置・サイズを調整）:
    python scripts/convert_predictions_to_shp.py \
        --pred  runs/<exp>/predictions_xxx.json \
        --out   output/predictions.shp \
        --tif   data/sample.tif \
        --epsg  6677

オプション:
    --gt        data/.../annotation.json
                指定すると image_id → ファイル名 のマッピングに使用
    --tif       元画像の tif パス（画像サイズの取得に使用）
    --tfw       tfw パス（省略時は --tif の拡張子を .tfw に置換したもの）
    --epsg      座標系 EPSG コード。0 の場合、--tif 指定時は 6677、
                未指定時はピクセル座標のまま（CRS なし）
    --no-pre-scale
                事前スケール補正 (W/(W-1), H/(H-1)) を行わない
"""

import argparse
import json
import os

try:
    import geopandas as gpd
    from shapely.geometry import Polygon
    from shapely.affinity import affine_transform, scale
    from PIL import Image
except ImportError:
    raise ImportError(
        "geopandas, shapely, pandas, Pillow が必要です: "
        "pip install geopandas shapely pandas pillow"
    )

# 巨大 tif で DecompressionBombError が出ないようにする
Image.MAX_IMAGE_PIXELS = None

DEFAULT_GEO_EPSG = 6677  # tif/tfw 指定時のデフォルト座標系（元スクリプトに合わせる）


# ---------------------------------------------------------------------------
# COCO → Polygon
# ---------------------------------------------------------------------------
def coco_segmentation_to_polygon(segmentation):
    """
    COCO segmentation [[x0,y0,x1,y1,...]] → Shapely Polygon
    複数リング（穴あり）には非対応（建物フットプリントは通常1リング）
    """
    coords = segmentation[0]
    pts = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
    if len(pts) < 3:
        return None
    # 末尾が始点と異なる場合は閉じる
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    return Polygon(pts)


def load_image_map(gt_path):
    """GT JSON から {image_id: file_name} のマップを返す"""
    with open(gt_path) as f:
        gt = json.load(f)
    return {img["id"]: img["file_name"] for img in gt.get("images", [])}


# ---------------------------------------------------------------------------
# TFW / TIF によるジオリファレンス
# ---------------------------------------------------------------------------
def read_tfw(tfw_path):
    """
    tfw を読み込み、アフィン変換パラメータを返す。
    tfw の並び: A(x scale), D(y rotation), B(x rotation), E(y scale), C, F
    C, F は左上ピクセル「中心」の座標なので、左上「角」に補正する。
    """
    with open(tfw_path, "r") as f:
        lines = f.readlines()

    A = float(lines[0].strip())  # x方向のスケール
    D = float(lines[1].strip())  # 行方向の回転（通常は0）
    B = float(lines[2].strip())  # 列方向の回転（通常は0）
    E = float(lines[3].strip())  # y方向のスケール（負の値が多い）
    C = float(lines[4].strip()) - A / 2  # 左上ピクセル角のx座標
    F = float(lines[5].strip()) - E / 2  # 左上ピクセル角のy座標

    return A, D, B, E, C, F


def pre_scale_gdf(gdf, tif_path):
    """
    tif のピクセルサイズ (W, H) から W/(W-1), H/(H-1) の倍率を求め、
    全体バウンディングボックスの左上(minx, miny)を基準に拡大する。
    """
    minx, miny, _, _ = gdf.total_bounds

    with Image.open(tif_path) as img:
        pixel_x, pixel_y = img.size  # (width, height)

    scale_x = pixel_x / (pixel_x - 1)
    scale_y = pixel_y / (pixel_y - 1)

    gdf = gdf.copy()
    gdf["geometry"] = gdf["geometry"].apply(
        lambda geom: scale(geom, xfact=scale_x, yfact=scale_y, origin=(minx, miny))
    )
    return gdf


def apply_tfw(gdf, tfw_path):
    """tfw のアフィン変換を全ジオメトリに適用する。"""
    A, D, B, E, C, F = read_tfw(tfw_path)

    # shapely.affinity.affine_transform 用: (a, b, d, e, xoff, yoff)
    transform_params = [A, B, D, E, C, F]

    gdf = gdf.copy()
    gdf["geometry"] = gdf["geometry"].apply(
        lambda geom: affine_transform(geom, transform_params)
    )
    return gdf


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Pix2Poly 推論 JSON → Shapefile 変換（tfw による位置・サイズ調整付き）"
    )
    parser.add_argument(
        "--pred", required=True,
        help="推論結果 JSON のパス（COCO detection format）"
    )
    parser.add_argument(
        "--out", required=True,
        help="出力 .shp ファイルのパス（例: output/predictions.shp）"
    )
    parser.add_argument(
        "--gt", default=None,
        help="GT annotation.json（image_id → file_name マッピング用、省略可）"
    )
    parser.add_argument(
        "--tif", default=None,
        help="元画像の tif パス（画像サイズ取得用、省略可）"
    )
    parser.add_argument(
        "--tfw", default=None,
        help="tfw ファイルのパス（省略時は --tif の拡張子を .tfw に置換）"
    )
    parser.add_argument(
        "--epsg", type=int, default=0,
        help="出力座標系の EPSG コード。0 = tif/tfw 指定時は 6677、未指定時はピクセル座標のまま"
    )
    parser.add_argument(
        "--no-pre-scale", action="store_true",
        help="事前スケール補正 (W/(W-1), H/(H-1)) を行わない"
    )
    args = parser.parse_args()

    # tfw パスの決定
    tfw_path = args.tfw
    if tfw_path is None and args.tif:
        tfw_path = os.path.splitext(args.tif)[0] + ".tfw"
    use_georef = tfw_path is not None

    if use_georef:
        if not os.path.exists(tfw_path):
            raise FileNotFoundError(f"tfw が見つかりません: {tfw_path}")
        if not args.no_pre_scale:
            if not args.tif:
                raise ValueError(
                    "事前スケール補正には --tif が必要です（不要なら --no-pre-scale を指定）"
                )
            if not os.path.exists(args.tif):
                raise FileNotFoundError(f"tif が見つかりません: {args.tif}")

    # ---- 推論 JSON 読み込み ----
    print(f"[1/5] 推論 JSON を読み込み中: {args.pred}")
    with open(args.pred) as f:
        predictions = json.load(f)

    # COCO detection format: リストの場合とキー "annotations" の両方に対応
    if isinstance(predictions, list):
        anns = predictions
    elif "annotations" in predictions:
        anns = predictions["annotations"]
    else:
        raise ValueError("予期しない JSON フォーマットです（list または 'annotations' キーが必要）")

    print(f"   アノテーション数: {len(anns)} 件")

    # ---- GT マップ（省略可） ----
    image_map = {}
    if args.gt:
        print(f"[2/5] GT JSON を読み込み中: {args.gt}")
        image_map = load_image_map(args.gt)
    else:
        print("[2/5] GT JSON はスキップ（--gt 未指定）")

    # ---- ポリゴン変換 ----
    print("[3/5] ポリゴンを変換中...")
    records = []
    skipped = 0

    for ann in anns:
        if not ann.get("segmentation"):
            skipped += 1
            continue

        poly = coco_segmentation_to_polygon(ann["segmentation"])
        if poly is None or not poly.is_valid:
            poly = poly.buffer(0) if poly else None  # 自己交差を修復
        if poly is None or poly.is_empty:
            skipped += 1
            continue

        record = {
            "geometry":   poly,
            "ann_id":     ann.get("id", -1),
            "image_id":   ann.get("image_id", -1),
            "score":      round(float(ann.get("score", -1)), 4),
            "area":       round(float(ann.get("area", 0)), 2),
            "category":   ann.get("category_id", -1),
        }
        if image_map:
            record["file_name"] = image_map.get(ann.get("image_id"), "")

        records.append(record)

    print(f"   変換成功: {len(records)} 件 / スキップ: {skipped} 件")

    if not records:
        raise RuntimeError("変換できるポリゴンがありません")

    gdf = gpd.GeoDataFrame(records, geometry="geometry")

    # ---- tif / tfw による位置・サイズ調整 ----
    if use_georef:
        print("[4/5] tfw に基づいて位置・サイズを調整中...")
        if not args.no_pre_scale:
            print(f"   事前スケール補正: {args.tif}")
            gdf = pre_scale_gdf(gdf, args.tif)
        else:
            print("   事前スケール補正: スキップ（--no-pre-scale）")
        print(f"   アフィン変換: {tfw_path}")
        gdf = apply_tfw(gdf, tfw_path)
    else:
        print("[4/5] 位置調整はスキップ（--tif / --tfw 未指定）")

    # ---- 座標系設定 & 保存 ----
    print(f"[5/5] Shapefile を保存中: {args.out}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    epsg = args.epsg
    if (not epsg) and use_georef:
        epsg = DEFAULT_GEO_EPSG

    if epsg:
        gdf = gdf.set_crs(epsg=epsg, allow_override=True)
        print(f"   座標系: EPSG:{epsg}")
    else:
        print("   座標系: ピクセル座標（CRS なし）")

    gdf.to_file(args.out, driver="ESRI Shapefile", encoding="utf-8")
    print(f"\n✅ 完了: {args.out}")
    print("   .shp / .shx / .dbf / .prj が同フォルダに生成されました")


if __name__ == "__main__":
    main()
