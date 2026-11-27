"""
predict_png_shp.py
predict_png.py をベースに、shpファイル(建物ポリゴン)の各ポリゴンを中心として
画像を切り出し、Pix2Polyで推論するスクリプト。

処理の流れ:
  1. tfw(ワールドファイル)で shp のワールド座標を画像のピクセル座標に変換する
  2. shp の各ポリゴンの中心を中心として tile_size x tile_size の画像を切り出す
     - ポリゴン全体が収まらない場合は、収まる大きさの正方形で切り出し、
       tile_size x tile_size に縮小して推論する
  3. 各切り出し画像で推論し、切り出しの中心にあるポリゴン1つだけを残す
  4. 縮小していた場合は元のスケールに戻し、位置ズレしないよう元画像の座標へ変換して結合する

座標の規約:
  出力座標は predict_png.py と同じ「ピクセルの縁を整数とする連続座標」
  (画素 (col,row) は [col, col+1] x [row, row+1] の範囲、画像左上の角が (0,0))。
  tfw の (C,F) は左上画素の「中心」の座標なので、col/row に +0.5 して合わせている。

前提:
  - shp と tfw は同じ座標系であること(.prj は確認しない)
  - pip install shapely（shpは標準ライブラリ struct で直接読むため pyshp/geopandas は不要）

使い方:
    python predict_png_shp.py \
        -e runs/<experiment_folder> \
        -c <checkpoint_name> \
        --img_path data/mitaka_ortho_dsm_diff_16cm_max15_test/09LD1346.png \
        --shp_path data/09LD1346.shp \
        --tfw_path data/09LD1346.tfw \
        --output predictions_09LD1346.json \
        --tile_size 224 \
        --batch_size 24
"""

import os
import sys
import math
import struct
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from shapely.geometry import Polygon, Point

# Pix2Polyのモジュール
# 同じディレクトリに配置された Pix2Poly 本体を読み込む。
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CFG
from tokenizer import Tokenizer
from utils import seed_everything, test_generate, postprocess, permutations_to_polygons
from models.model import Encoder, Decoder, EncoderDecoder

# =============================================================================
# 引数解析
# =============================================================================
def parse_args(argv=None):
    """入力・モデル・推論条件をコマンドラインから取得する。"""
    parser = argparse.ArgumentParser(
        description="建物 Shapefile を基準にオルソ画像を切り出し、Pix2Poly の推論結果を JSON に保存する。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    inputs = parser.add_argument_group("入力")
    inputs.add_argument("--img_path", required=True, metavar="IMAGE",
                        help="オルソ画像のパス")
    inputs.add_argument("--shp_path", required=True, metavar="SHP",
                        help="切り出し位置を決める建物ポリゴンの Shapefile")
    inputs.add_argument("--tfw_path", metavar="WORLD_FILE",
                        help="ワールドファイル。省略時は画像と同名の .tfw / .pgw を探す")

    model = parser.add_argument_group("モデル")
    model.add_argument("-e", "--experiment_path", required=True, metavar="EXPERIMENT",
                       help="実験フォルダのパス。末尾の名前から runs/<実験名>/logs/checkpoints を参照する")
    model.add_argument("-c", "--checkpoint_name", required=True, metavar="NAME",
                       help="チェックポイント名（.pth を除く）")

    inference = parser.add_argument_group("切り出し・推論")
    inference.add_argument("--tile_size", type=int, default=224, metavar="PX",
                           help="モデルに渡す正方形画像の一辺のサイズ [px]")
    inference.add_argument("--batch_size", type=int, default=24, metavar="N",
                           help="1バッチで推論する切り出し画像の枚数")
    inference.add_argument("--center_mode", choices=["bbox", "centroid"], default="bbox",
                           help="切り出し中心の決め方（bbox: 外接矩形の中心、centroid: 重心）")
    inference.add_argument("--fit_margin", type=float, default=0.0, metavar="PX",
                           help="ポリゴンと切り出し枠の間の余白 [モデル入力スケールの px]")
    inference.add_argument("--max_crop_size", type=int, default=2048, metavar="PX",
                           help="元画像での切り出しサイズの上限 [px]。超える建物はスキップする")

    filtering = parser.add_argument_group("ポリゴンの選択・後処理")
    filtering.add_argument("--center_tol", type=float, default=20.0, metavar="PX",
                           help="中心ポリゴンの選択許容距離 [モデル入力スケールの px]。0なら中心点を含むもののみ")
    filtering.add_argument("--nms_iou", type=float, default=0.5, metavar="IOU",
                           help="重複ポリゴンを除去する NMS の IoU 閾値")
    filtering.add_argument("--min_area", type=float, default=50.0, metavar="PX2",
                           help="採用するポリゴンの最小面積 [元画像スケールの px²]")

    outputs = parser.add_argument_group("出力")
    outputs.add_argument("--output", default="predictions.json", metavar="JSON",
                         help="推論結果 JSON の保存先")
    outputs.add_argument("--save_crops", metavar="DIR",
                         help="指定時のみ、モデルに渡す切り出し画像を保存するディレクトリ")
    return parser.parse_args(argv)

# =============================================================================
# モデルのロード
# =============================================================================
def load_model(experiment_path, checkpoint_name):
    EXPERIMENT_NAME = os.path.basename(os.path.realpath(experiment_path))
    checkpoint_path = f"runs/{EXPERIMENT_NAME}/logs/checkpoints/{checkpoint_name}.pth"

    # 位置埋め込みの長さは 2 * 頂点数 + 1。モデル構築前に学習時の設定に合わせる。
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint['state_dict']
    position_shape = state_dict['decoder.decoder_pos_embed'].shape
    if (len(position_shape) != 3 or position_shape[0] != 1
            or position_shape[2] != 256 or position_shape[1] < 3
            or position_shape[1] % 2 != 1):
        raise ValueError(f"非対応のデコーダー位置埋め込み形状です: {position_shape}")
    CFG.N_VERTICES = (position_shape[1] - 1) // 2
    CFG.MAX_LEN = position_shape[1] + 1
    CFG.generation_steps = position_shape[1]
    print(f"チェックポイント設定: N_VERTICES={CFG.N_VERTICES}, MAX_LEN={CFG.MAX_LEN}")

    tokenizer = Tokenizer(
        num_classes=1,
        num_bins=CFG.NUM_BINS,
        width=CFG.INPUT_WIDTH,
        height=CFG.INPUT_HEIGHT,
        max_len=CFG.MAX_LEN
    )
    CFG.PAD_IDX = tokenizer.PAD_code

    encoder = Encoder(model_name=CFG.MODEL_NAME, pretrained=False, out_dim=256)
    decoder = Decoder(
        cfg=CFG,
        vocab_size=tokenizer.vocab_size,
        encoder_len=CFG.NUM_PATCHES,
        dim=256,
        num_heads=8,
        num_layers=6
    )
    model = EncoderDecoder(cfg=CFG, encoder=encoder, decoder=decoder)
    model.to(CFG.DEVICE)

    model.load_state_dict(state_dict)
    epoch = checkpoint['epochs_run']
    print(f"チェックポイントをロードしました（epoch: {epoch}）")

    model.eval()
    return model, tokenizer

# =============================================================================
# tfw / shp の読み込み
# =============================================================================
def load_world_file(path):
    """
    ワールドファイル(6行)を読み、アフィン変換 (M, origin) を返す。
      X = A*col + B*row + C
      Y = D*col + E*row + F      （col,row は画素中心の添字。(C,F)は左上画素の中心）
    行の順序は A, D, B, E, C, F。
    """
    with open(path) as f:
        vals = [float(line.strip()) for line in f if line.strip()]
    if len(vals) < 6:
        raise ValueError(f"ワールドファイルの形式が不正です（6行必要）: {path}")
    a, d, b, e, c, f_ = vals[:6]
    M = np.array([[a, b], [d, e]], dtype=np.float64)
    origin = np.array([c, f_], dtype=np.float64)
    return M, origin


def world_to_pixel(xy, inv_M, origin):
    """
    ワールド座標 (N,2) → 画像座標 (N,2)。
    出力は「ピクセルの縁を整数とする連続座標」(左上の角が (0,0))。
    """
    xy = np.asarray(xy, dtype=np.float64)[:, :2]
    return (xy - origin) @ inv_M.T + 0.5


def read_shp_outer_rings(shp_path):
    """
    .shp(バイナリ)を標準ライブラリ struct で直接読み、Polygon系レコードの外周リングを返す。
    対応する形状タイプ: 5=Polygon, 15=PolygonZ, 25=PolygonM（Z/Mの値は無視）
    戻り値: (records, n_skipped)
      records: list of (record_index, [ring (N,2) ndarray, ...])
      record_index は .shp 内のレコードの順番（0始まり）
    シェープファイルの仕様では、外周は時計回り、穴は反時計回り。
    穴は無視し、時計回りのリングだけを外周として返す。
    （時計回りが1つもない=向きが不正なデータの場合は、全リングを外周とみなす）
    """
    with open(shp_path, "rb") as f:
        data = f.read()
    if len(data) < 100 or struct.unpack(">i", data[0:4])[0] != 9994:
        raise ValueError(f"shpファイルの形式が不正です: {shp_path}")
    end = min(struct.unpack(">i", data[24:28])[0] * 2, len(data))  # ファイル長は16bitワード単位

    records, n_skipped = [], 0
    pos, rec_idx = 100, 0
    while pos + 8 <= end:
        content_words = struct.unpack(">ii", data[pos:pos + 8])[1]   # (レコード番号, 内容長)
        start_c = pos + 8
        stop_c = start_c + content_words * 2
        pos = stop_c
        content = data[start_c:stop_c]
        idx = rec_idx
        rec_idx += 1

        if len(content) < 44 or struct.unpack("<i", content[:4])[0] not in (5, 15, 25):
            n_skipped += 1   # Null形状・Polygon以外
            continue

        # 形状タイプ(4) + bbox(32) の後に NumParts, NumPoints, Parts[], Points[]
        num_parts, num_points = struct.unpack("<ii", content[36:44])
        parts = np.frombuffer(content, dtype="<i4", count=num_parts, offset=44)
        pts = np.frombuffer(content, dtype="<f8", count=num_points * 2,
                            offset=44 + 4 * num_parts).reshape(-1, 2)

        bounds = list(parts) + [num_points]
        rings = [pts[bounds[k]:bounds[k + 1]] for k in range(num_parts)]
        rings = [r for r in rings if len(r) >= 4]   # 閉じたリング(3頂点+閉じ点)未満は除外

        def signed_area(r):
            return 0.5 * np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])

        outer = [r for r in rings if signed_area(r) < 0]   # 時計回り = 外周
        if not outer:
            outer = rings
        if not outer:
            n_skipped += 1
            continue
        records.append((idx, outer))
    return records, n_skipped


def load_shp_polygons(shp_path, inv_M, origin):
    """
    shpの各ポリゴン(複数パーツは外周ごとに分解)の外周を画像座標に変換して返す。
    戻り値: list of {"shp_index": int, "pts": (N,2) ndarray}
    穴(内周)は無視する。Polygon 以外のジオメトリはスキップする。
    """
    records, n_skipped = read_shp_outer_rings(shp_path)
    items = []
    for idx, rings in records:
        for ring in rings:
            items.append({"shp_index": idx, "pts": world_to_pixel(ring, inv_M, origin)})
    if n_skipped:
        print(f"[警告] Polygon以外/空のジオメトリを {n_skipped} 件スキップしました")
    return items

# =============================================================================
# 切り出しの計画・実行・座標の逆変換
# =============================================================================
def plan_crop(pts, tile_size, fit_margin=0.0, center_mode="bbox"):
    """
    ポリゴン(画像座標)を中心とする正方形の切り出し領域を決める。
    戻り値: (x0, y0, crop_size)  切り出しは img[y0:y0+crop_size, x0:x0+crop_size]
      - ポリゴンが tile_size に収まる → crop_size = tile_size（縮小なし）
      - 収まらない → 収まる最小の整数サイズ（後で tile_size に縮小する）
    """
    minx, miny = pts.min(axis=0)
    maxx, maxy = pts.max(axis=0)
    if center_mode == "centroid":
        c = Polygon(pts).centroid
        cx, cy = c.x, c.y
    else:
        cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0

    half = max(cx - minx, maxx - cx, cy - miny, maxy - cy)  # 中心から端までの最大距離
    avail = tile_size - 2.0 * fit_margin
    # +1 は、切り出し原点を整数に丸める際(最大0.5px)のずれでポリゴンが欠けないための余裕
    crop_size = max(tile_size, int(math.ceil(2.0 * half * tile_size / avail)) + 1)

    x0 = int(math.floor(cx - crop_size / 2.0 + 0.5))
    y0 = int(math.floor(cy - crop_size / 2.0 + 0.5))
    return x0, y0, crop_size


def extract_crop(img, x0, y0, crop_size, tile_size):
    """
    img から [x0,x0+crop_size) x [y0,y0+crop_size) を切り出す。
    画像外にはみ出す部分は predict_png.py と同様に BORDER_REFLECT で埋める。
    crop_size != tile_size の場合は tile_size x tile_size に縮小する(INTER_AREA)。
    """
    H, W = img.shape[:2]
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + crop_size, W), min(y0 + crop_size, H)
    patch = img[sy0:sy1, sx0:sx1]

    pad_l, pad_t = sx0 - x0, sy0 - y0
    pad_r, pad_b = (x0 + crop_size) - sx1, (y0 + crop_size) - sy1
    if pad_l > 0 or pad_t > 0 or pad_r > 0 or pad_b > 0:
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT)

    if crop_size != tile_size:
        patch = cv2.resize(patch, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    return patch


def model_to_image(pts_xy, x0, y0, crop_size, input_size):
    """
    モデル出力座標 (x, y)（範囲 [0, input_size]）を元画像座標に戻す。
    モデル入力は crop_size を input_size に縮小(または等倍)した画像なので、
    拡大率は crop_size / input_size。縁基準の連続座標なので半画素のずれは生じない。
    """
    out = np.asarray(pts_xy, dtype=np.float64) * (crop_size / float(input_size))
    out[:, 0] += x0
    out[:, 1] += y0
    return out

# =============================================================================
# coords の整形（predict_inria_coco_val_set.py と同じ処理）
# =============================================================================
def build_coords(all_coords, cfg, tokenizer):
    coords = []
    for i in range(len(all_coords)):
        if all_coords[i] is not None:
            coord = torch.from_numpy(all_coords[i])
        else:
            coord = torch.tensor([])
        padd = torch.ones((cfg.N_VERTICES - len(coord), 2)).fill_(tokenizer.PAD_code)
        coord = torch.cat([coord, padd], dim=0)
        coords.append(coord)
    return coords

# =============================================================================
# 中心にあるポリゴンの選択
# =============================================================================
def pick_center_polygon(cands, center_xy, tol, min_area):
    """
    cands: 推論ポリゴン(画像座標, (N,2))のリスト。
    center_xy に最も近いポリゴンの添字を返す（中心点を含むものは距離0）。
    距離が tol を超えるもの、面積が min_area 未満のものは対象外。該当なしは None。
    距離が同じ場合は重心が中心に近いものを選ぶ。
    """
    pt = Point(center_xy)
    best_i, best_key = None, None
    for i, pts in enumerate(cands):
        try:
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.area < min_area:
                continue
            d = poly.distance(pt)
            if d > tol:
                continue
            key = (d, poly.centroid.distance(pt))
        except Exception:
            continue
        if best_key is None or key < best_key:
            best_i, best_key = i, key
    return best_i

# =============================================================================
# ポリゴンNMS（IoUベースの重複除去）。残すポリゴンの添字を返す
# =============================================================================
def polygon_nms(polygons_flat, iou_thresh=0.5):
    """
    polygons_flat: list of [x0,y0, x1,y1, ...]
    外接矩形が重ならない組はIoU計算を省略する（numpyで一括判定）。
    """
    n = len(polygons_flat)
    polys = []
    bounds = np.full((n, 4), np.nan)
    for i, p in enumerate(polygons_flat):
        try:
            poly = Polygon(np.array(p).reshape(-1, 2))
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                poly = None
        except Exception:
            poly = None
        polys.append(poly)
        if poly is not None:
            bounds[i] = poly.bounds

    keep = []
    used = np.zeros(n, dtype=bool)
    idx_all = np.arange(n)
    for i in range(n):
        if used[i] or polys[i] is None:
            continue
        keep.append(i)
        bx0, by0, bx1, by1 = bounds[i]
        mask = (~used) & (idx_all > i) \
            & (bounds[:, 0] <= bx1) & (bounds[:, 2] >= bx0) \
            & (bounds[:, 1] <= by1) & (bounds[:, 3] >= by0)
        for j in np.where(mask)[0]:
            try:
                inter = polys[i].intersection(polys[j]).area
                union = polys[i].union(polys[j]).area
                if union > 0 and inter / union > iou_thresh:
                    used[j] = True
            except Exception:
                pass
    return keep

# =============================================================================
# メイン処理
# =============================================================================
def main():
    args = parse_args()
    seed_everything(42)

    # --- 画像読み込み ---
    print(f"画像を読み込み中: {args.img_path}")
    img = cv2.imread(args.img_path)
    if img is None:
        raise FileNotFoundError(f"画像が見つかりません: {args.img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    print(f"画像サイズ: {W} x {H}")

    # --- ワールドファイル ---
    tfw_path = args.tfw_path
    if tfw_path is None:
        for ext in (".tfw", ".pgw"):
            cand = Path(args.img_path).with_suffix(ext)
            if cand.exists():
                tfw_path = str(cand)
                break
        if tfw_path is None:
            raise FileNotFoundError("--tfw_path を指定してください（画像と同名の .tfw/.pgw が見つかりません）")
    M, origin = load_world_file(tfw_path)
    inv_M = np.linalg.inv(M)
    print(f"ワールドファイル: {tfw_path}")

    # --- shp 読み込み（画像座標へ変換） ---
    items = load_shp_polygons(args.shp_path, inv_M, origin)
    print(f"shpポリゴン数: {len(items)}")

    # --- 切り出しの計画 ---
    jobs = []
    n_outside = n_too_large = n_scaled = 0
    for k, item in enumerate(items):
        x0, y0, crop_size = plan_crop(item["pts"], args.tile_size,
                                      args.fit_margin, args.center_mode)
        center = (x0 + crop_size / 2.0, y0 + crop_size / 2.0)
        if not (0 <= center[0] < W and 0 <= center[1] < H):
            n_outside += 1
            continue
        if crop_size > args.max_crop_size:
            n_too_large += 1
            continue
        if crop_size != args.tile_size:
            n_scaled += 1
        jobs.append({"id": k, "shp_index": item["shp_index"],
                     "x0": x0, "y0": y0, "crop_size": crop_size, "center": center})
    print(f"切り出し数: {len(jobs)}（うち縮小あり: {n_scaled}）"
          f" / 画像外のためスキップ: {n_outside} / サイズ超過でスキップ: {n_too_large}")

    if args.save_crops:
        Path(args.save_crops).mkdir(parents=True, exist_ok=True)

    # --- モデルのロード ---
    model, tokenizer = load_model(args.experiment_path, args.checkpoint_name)

    transform = A.Compose([
        A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0], max_pixel_value=255.0),
        ToTensorV2()
    ])

    # --- バッチ推論 ---
    selected = []   # {"shp_index", "pts"}（元画像座標）
    n_no_center = 0

    print("推論中...")
    with torch.no_grad():
        for i in tqdm(range(0, len(jobs), args.batch_size)):
            batch_jobs = jobs[i:i + args.batch_size]

            # 切り出しはバッチごとに作る（全件を一度にメモリに載せない）
            crops = [extract_crop(img, j["x0"], j["y0"], j["crop_size"], args.tile_size)
                     for j in batch_jobs]
            if args.save_crops:
                for j, c in zip(batch_jobs, crops):
                    cv2.imwrite(os.path.join(args.save_crops, f"crop_{j['id']:06d}.png"),
                                cv2.cvtColor(c, cv2.COLOR_RGB2BGR))

            batch = torch.stack([transform(image=c)['image'] for c in crops]).to(CFG.DEVICE)

            batch_preds, batch_confs, perm_preds = test_generate(
                model, batch, tokenizer,
                max_len=CFG.generation_steps, top_k=0, top_p=1
            )

            vertex_coords, confs = postprocess(batch_preds, batch_confs, tokenizer)
            coords = build_coords(vertex_coords, CFG, tokenizer)

            batch_polygons = permutations_to_polygons(perm_preds, coords, out='torch')

            for ip, pp in enumerate(batch_polygons):
                job = batch_jobs[ip]

                # このクロップで推論された全ポリゴンを元画像座標へ戻す
                cands = []
                for p in pp:
                    p = p[p[:, 0] != tokenizer.PAD_code]   # PADトークンを除去
                    if len(p) < 3:
                        continue
                    p = torch.fliplr(p)                    # (row, col) → (x, y)
                    pts = model_to_image(p.detach().cpu().numpy(),
                                         job["x0"], job["y0"], job["crop_size"], CFG.INPUT_WIDTH)
                    # 画像外は鏡映パディング由来の偽の領域なので、元画像の範囲にクリップする
                    pts[:, 0] = np.clip(pts[:, 0], 0, W)
                    pts[:, 1] = np.clip(pts[:, 1], 0, H)
                    cands.append(pts)

                # 切り出しの中心にあるポリゴンだけを残す
                tol = args.center_tol * job["crop_size"] / args.tile_size
                best = pick_center_polygon(cands, job["center"], tol, args.min_area)
                if best is None:
                    n_no_center += 1
                    continue
                selected.append({"shp_index": job["shp_index"], "pts": cands[best]})

    print(f"中心ポリゴンが見つからなかった切り出し: {n_no_center} / {len(jobs)}")
    print(f"結合前のポリゴン数: {len(selected)}")

    # --- 結合（同じ建物が複数のshpポリゴンから選ばれた場合の重複除去） ---
    flats = [s["pts"].reshape(-1).tolist() for s in selected]
    keep = polygon_nms(flats, iou_thresh=args.nms_iou)
    print(f"NMS後のポリゴン数: {len(keep)}")

    # --- ポリゴンを閉じてCOCO形式で保存 ---
    results = []
    for k in keep:
        pts = selected[k]["pts"]
        pts_closed = np.concatenate([pts, pts[:1]], axis=0)
        xs, ys = pts[:, 0], pts[:, 1]
        bbox = [float(xs.min()), float(ys.min()),
                float(xs.max() - xs.min()), float(ys.max() - ys.min())]
        results.append({
            "image_id": 0,
            "category_id": 100,
            "score": 1,
            "segmentation": [pts_closed.reshape(-1).tolist()],
            "bbox": bbox,
            "shp_index": int(selected[k]["shp_index"]),
        })

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f)
    print(f"結果を保存しました: {args.output}  （{len(results)} ポリゴン）")


if __name__ == "__main__":
    main()
