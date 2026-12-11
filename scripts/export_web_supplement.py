# -*- coding: utf-8 -*-
"""Web supplement for the project page (CA-DFDS repo gradio_demo/LAB_CAPTURE_REQUEST.md §1, §2, §4).

Writes <web>/docs/web_demo_supplement/ (independent folder; nothing else in the web repo is touched):

masks/   §1 — the existing hand-drawn test masks matched to the 48 web samples (red/green/blue/black × T01–T12, shot 01)
  png/<color>_T<nn>_<d>m.png      original-size binary mask (255 = vehicle, 0 = background), from <color>/…_mask/T<n>.npy
  overlay/<color>_T<nn>_<d>m.jpg  960×720 overlay (vehicle tinted, outline)
  check_overview.jpg               4 colours × 12 distances pairing check
  manifest.csv, masks.json, missing.csv, INVENTORY.md

weights/ §2 — data for the CIECAM02 channel-weight explorer (index.html / weights.js / weights.css written by hand, not here)
  samples.json      per sample: GT, full-resolution 3×3 covariance Σ of the Laplacian responses (J, a_c, b_c) inside the mask
                    (σ(w) = sqrt(wᵀΣw), exact for any weights), formal result (paper weights + `opt` curve), grayscale baseline
  baseline.json     reproduction check: Σ recomputed from the raw PNG + mask (cadfds_core, CPU) vs the feature file vs steps.json
  img/<id>.jpg      preview of the input (512×384)
  planes/<id>_lap.png   RGB = signed Laplacian of J, a_c, b_c, int8 + 128 with FIXED global scales (preview: every 4th pixel
                        of the full-resolution response — values are exact samples, not averages)
  planes/<id>_ch.png    RGB = J, a_c, b_c mapped to 0–255 with FIXED global ranges (display only)
  planes/<id>_mask.png  preview mask; zoom/<id>_*.png the same planes for a 192×192 full-resolution window on a vehicle edge
Usage: python scripts/export_web_supplement.py [--web ../CA-DFDS] [--skip-weights]
"""
import os, sys, csv, json, glob, re, argparse, hashlib, time
import numpy as np
import cv2
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cadfds_core as C

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
DS = 'Test_dataset_Focus1500cm_f1.4_f22.0'
COLORS = ['red', 'green', 'blue', 'black']
CAL = json.load(open(os.path.join(ROOT, 'results', 'calibration_methods.json'), encoding='utf-8'))
STRIDE, ZOOM = 4, 192
LAP_SCALE = None          # filled in pass 1 (global, per channel)
CH_RANGE = [(0.0, 100.0), (-60.0, 60.0), (-60.0, 60.0)]      # J, a_c, b_c display ranges (fixed)

ap = argparse.ArgumentParser(); ap.add_argument('--web', default=os.path.join(os.path.dirname(ROOT), 'CA-DFDS'))
ap.add_argument('--skip-weights', action='store_true'); a = ap.parse_args()
OUT = os.path.join(a.web, 'docs', 'web_demo_supplement')
rel = lambda p: os.path.relpath(p, os.path.dirname(DATA)).replace('\\', '/')


def samples():
    per = {(r['color'], int(r['T'])): r for r in csv.DictReader(open(os.path.join(ROOT, 'results', 'demo', 'C-E1_method_compare', 'per_frame.csv'), encoding='utf-8-sig'))}
    out, miss = [], []
    for c in COLORS:
        for t in range(1, 13):
            d = round(1.2 + 0.5 * (t - 1), 1)
            img = os.path.join(DATA, f'firetruck_{c}', DS, f'T{t:02d}', 'R', f'D{d}_shot01.png')
            mk = os.path.join(DATA, f'firetruck_{c}', DS + '_mask', f'T{t}.npy')
            sid = f'{c}_T{t:02d}_{d}m'
            if not os.path.exists(img) or not os.path.exists(mk):
                miss.append(dict(sample_id=sid, color=c, gt_m=d, reason='image missing' if not os.path.exists(img) else 'mask missing', searched=rel(mk)))
                continue
            out.append(dict(id=sid, color=c, T=t, gt_m=d, img=img, mask=mk, per=per.get((c, t))))
    return out, miss


def export_masks(S, miss):
    od = os.path.join(OUT, 'masks'); [os.makedirs(os.path.join(od, s), exist_ok=True) for s in ('png', 'overlay')]
    rows, js, thumbs = [], {}, {}
    for s in S:
        img = C.imread(s['img']); m = np.load(s['mask']) > 0
        assert m.shape == img.shape[:2], s['id']
        cv2.imwrite(os.path.join(od, 'png', s['id'] + '.png'), m.astype(np.uint8) * 255)
        ov = img.copy(); ov[m] = (0.6 * ov[m] + 0.4 * np.array([46, 58, 176])).astype(np.uint8)     # #B03A2E tint (BGR)
        ov[~m] = (0.45 * ov[~m]).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(ov, cs, -1, (255, 255, 255), 6)
        ov = cv2.resize(ov, (960, 720), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(od, 'overlay', s['id'] + '.jpg'), ov, [cv2.IMWRITE_JPEG_QUALITY, 85]); thumbs[s['id']] = ov
        ys, xs = np.nonzero(m); box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        p = s['per'] or {}
        est = float(p['cadfds_m']) if p else None
        rows.append(dict(sample_id=s['id'], color=s['color'], gt_m=s['gt_m'], T=s['T'], image_path=rel(s['img']), mask_path=rel(s['mask']),
                         mask_source='hand-drawn (get_mask.py brush tool, Carla-0.10.0-Win64-Shipping/get_mask.py)',
                         mask_md5=hashlib.md5(np.load(s['mask']).tobytes()).hexdigest(), mask_pixels=int(m.sum()),
                         bbox_x0=box[0], bbox_y0=box[1], bbox_x1=box[2], bbox_y1=box[3],
                         cadfds_estimate_m=est, cadfds_error_m=round(est - s['gt_m'], 4) if est is not None else None,
                         result_file='CA-DFDS-finals/results/demo/C-E1_method_compare/per_frame.csv'))
        js.setdefault(s['color'], {})[f"{s['gt_m']:.1f}"] = dict(sample_id=s['id'], available=True, mask=f"masks/png/{s['id']}.png",
                                                                  overlay=f"masks/overlay/{s['id']}.jpg", bbox_xyxy=box, source='hand-drawn',
                                                                  image_size=[m.shape[1], m.shape[0]], full_frame=bool(m.all()))
    for r in miss:
        js.setdefault(r['color'], {})[f"{r['gt_m']:.1f}"] = dict(sample_id=r['sample_id'], available=False, reason=r['reason'])
    with open(os.path.join(od, 'manifest.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(od, 'missing.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['sample_id', 'color', 'gt_m', 'reason', 'searched']); w.writeheader(); w.writerows(miss)
    json.dump(dict(note='Hand-drawn masks of the original evaluation (one per distance T01–T12; the four colour folders hold '
                        'byte-identical copies). Index: masks[color][distance_m]. Full-frame = the car fills the whole image (1.2 m).',
                   generated=time.strftime('%Y-%m-%d'), masks=js), open(os.path.join(od, 'masks.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    # pairing overview
    tw, th = 240, 180
    grid = np.full((len(COLORS) * (th + 30) + 40, 12 * tw + 120, 3), 255, np.uint8)
    for i, c in enumerate(COLORS):
        cv2.putText(grid, c, (8, 40 + i * (th + 30) + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2, cv2.LINE_AA)
        for t in range(1, 13):
            d = round(1.2 + 0.5 * (t - 1), 1); sid = f'{c}_T{t:02d}_{d}m'
            if sid in thumbs:
                y, x = 40 + i * (th + 30), 120 + (t - 1) * tw
                grid[y:y + th, x:x + tw - 4] = cv2.resize(thumbs[sid], (tw - 4, th))
            if i == 0:
                cv2.putText(grid, f'{d} m', (120 + (t - 1) * tw + 80, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(od, 'check_overview.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return rows


def alignment_evidence():
    """byte-identical masks across colours + sub-pixel image alignment (phase correlation of gradient magnitude)."""
    ev = []
    def edge(c, t):
        p = os.path.join(DATA, f'firetruck_{c}', DS, f'T{t:02d}', 'R'); g = cv2.imread(os.path.join(p, sorted(os.listdir(p))[0]), 0).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    for t in range(1, 13):
        md5 = {c: hashlib.md5(np.load(os.path.join(DATA, f'firetruck_{c}', DS + '_mask', f'T{t}.npy')).tobytes()).hexdigest() for c in COLORS}
        r = edge('red', t)
        sh = {c: [round(v, 2) for v in cv2.phaseCorrelate(r, edge(c, t))[0]] for c in COLORS[1:]}
        ev.append(dict(T=t, masks_identical=len(set(md5.values())) == 1, shift_px_vs_red=sh))
    return ev


def inventory(rows, miss, ev):
    maxsh = max(abs(v) for e in ev for s in e['shift_px_vs_red'].values() for v in s)
    txt = f"""# 遮罩盤點（LAB_CAPTURE_REQUEST §1）— {time.strftime('%Y-%m-%d')}

產生：CA-DFDS-finals `scripts/export_web_supplement.py`（實驗室 RTX 5080 主機，原始資料 `<DATA>` = `Carla-0.10.0-Win64-Shipping/datas`）。

## 三個問題的答案

1. **三張展示圖背後的原始遮罩在哪裡？** `<DATA>/firetruck_red/{DS}_mask/T1.npy`、`T6.npy`、`T12.npy`（1.2／3.7／6.7 m），2048×1536 布林陣列。`C-C1_input_output/steps/*/1_mask.jpg` 就是由這三個檔案畫出的展示圖（`scripts/make_demo_assets.py` asset_C1）。
2. **48 張展示樣本能配到多少張原始遮罩？** **{len(rows)} / 48**（缺 {len(miss)} 張，見 `missing.csv`）。
3. **原評測用手繪還是模型遮罩？** 手繪。遮罩由學長用 `Carla-0.10.0-Win64-Shipping/get_mask.py`（OpenCV 筆刷工具，滑鼠塗抹後存成 `T<n>.npy`）產生；論文表 8 與 480 張 RMSE 0.337 m 都是用這組手繪遮罩。全自動遮罩（YOLO11 → SAM）是另外的實驗（RESULTS 補充 H，0.310 m），不在本資料夾。

## 盤點表

| 類別 | 樣本數 | 路徑 | 說明 |
|---|---|---|---|
| 已找到且配對成功 | {len(rows)} | `<DATA>/firetruck_<色>/{DS}_mask/T<n>.npy` | 原圖 `<DATA>/firetruck_<色>/{DS}/T<nn>/R/D<距離>_shot01.png`，尺寸都是 2048×1536 |
| 找到但無法確認配對 | 0 | — | — |
| 完全缺少 | {len(miss)} | — | {'—' if not miss else '見 missing.csv'} |

## 為什麼四個車色可以共用同一組遮罩（證據）

- 四個車色資料夾各有一份 `T1.npy`–`T12.npy`，**逐位元組相同**（12 個距離的 MD5 都一致，見 `manifest.csv` 的 `mask_md5`）。這是原資料本來的配置，不是本次複製。
- 四車色影像由同一支程式（`get_dataset2.py`）在同一地點、同一相機與目標擺放下產生，只改 `CAR_COLOR`。以梯度影像的相位相關檢查四色同距離影像的位移：最大 {maxsh:.2f} 像素（下表），即幾何一致。
- 背景亮度在不同車色間略有差異（直方圖自動曝光隨車色改變），不影響遮罩位置。
- 1.2 m（T01）的遮罩是整張影像（車輛占滿畫面），`masks.json` 標為 `full_frame: true`。

| T | 距離 (m) | 四色遮罩相同 | 相對紅色的影像位移 (x, y) 像素 |
|---|---|---|---|
""" + '\n'.join(f"| T{e['T']:02d} | {1.2 + 0.5 * (e['T'] - 1):.1f} | {'是' if e['masks_identical'] else '否'} | " +
                ', '.join(f"{c} ({s[0]}, {s[1]})" for c, s in e['shift_px_vs_red'].items()) + ' |' for e in ev) + """

## 檔案

- `png/`：原尺寸二值 PNG（車 255、背景 0），由 `.npy` 直接轉存，沒有縮放或修補。
- `overlay/`：960×720 疊圖（車輛紅色、外框白線、背景變暗）。
- `check_overview.jpg`：4 車色 × 12 距離配對總覽。
- `manifest.csv`：sample_id、車色、真實距離、原圖與遮罩路徑、遮罩來源、外接框、既有 CA-DFDS 估測與誤差（`results/demo/C-E1_method_compare/per_frame.csv`，論文權重＋`opt` 曲線）。
- `masks.json`：以 `masks[車色][距離]` 索引，含 `available`。
- `missing.csv`：對不到的樣本（目前沒有）。

沒有產生任何新遮罩；沒有改動既有評測數字。
"""
    open(os.path.join(OUT, 'masks', 'INVENTORY.md'), 'w', encoding='utf-8').write(txt)


# ------------------------------------------------------------------ §2 weights
def lap3(img):
    J, ac, bc = C.ciecam_channels(img)
    return np.stack([J, ac, bc]), np.stack([cv2.Laplacian(x, cv2.CV_64F, ksize=3) for x in (J, ac, bc)])


def zoom_window(m):
    ys, xs = np.nonzero(m); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    cx, cy = int(x0 + 0.12 * (x1 - x0)), int(y0 + 0.82 * (y1 - y0))      # lower-left: tail light / bumper edge
    h, w = m.shape
    zx, zy = int(np.clip(cx - ZOOM // 2, 0, w - ZOOM)), int(np.clip(cy - ZOOM // 2, 0, h - ZOOM))
    return zx, zy


def to_png(planes, path, kind, mask=None):
    """outside the mask the planes are never shown, so they are set to the neutral value (smaller PNG)."""
    if mask is not None:
        planes = np.where(mask[None], planes, 0.0 if kind == 'lap' else np.array([c[0] for c in CH_RANGE])[:, None, None])
    if kind == 'lap':
        q = np.stack([np.clip(np.round(planes[i] / LAP_SCALE[i]), -127, 127) + 128 for i in range(3)], -1)
    else:
        q = np.stack([np.clip((planes[i] - CH_RANGE[i][0]) / (CH_RANGE[i][1] - CH_RANGE[i][0]) * 255, 0, 255) for i in range(3)], -1)
    Image.fromarray(q.astype(np.uint8), 'RGB').save(path, optimize=True)


def export_weights(S):
    global LAP_SCALE
    od = os.path.join(OUT, 'weights'); [os.makedirs(os.path.join(od, s), exist_ok=True) for s in ('img', 'planes', 'zoom')]
    feats = {}
    for c in COLORS:
        z = np.load(os.path.join(ROOT, 'features', f'test_{c}.npz'), allow_pickle=True)
        for i, p in enumerate(z['path']):
            feats[os.path.normcase(os.path.abspath(str(p)))] = (z['cov'][i], float(z['gray'][i]))
    steps = json.load(open(os.path.join(ROOT, 'results', 'demo', 'C-C1_input_output', 'steps.json'), encoding='utf-8'))
    W0 = np.array(CAL['opt']['weights'])
    # pass 1: global Laplacian scales (99.5th percentile of |L| inside masks, over all samples, stride-sampled)
    t0 = time.time()
    absv = [[], [], []]
    for s in S:
        img = C.imread(s['img']); m = np.load(s['mask']) > 0
        ch, L = lap3(img)
        for i in range(3):
            absv[i].append(np.abs(L[i][::STRIDE, ::STRIDE][m[::STRIDE, ::STRIDE]]))
    LAP_SCALE = [float(np.percentile(np.concatenate(v), 99.5)) / 127 for v in absv]
    print(f'pass 1 {time.time() - t0:.0f}s, lap scale {LAP_SCALE}', flush=True)
    out, checks = [], []
    heat_ref = []
    for s in S:
        img = C.imread(s['img']); m = np.load(s['mask']) > 0
        ch, L = lap3(img)
        cov_raw = np.cov(np.stack([l[m] for l in L]), bias=True)
        fc = feats.get(os.path.normcase(os.path.abspath(s['img'])))
        sig_raw = C.sigma_eq5(cov_raw, W0); sig_feat = C.sigma_eq5(fc[0], W0) if fc else None
        pred = float(np.polyval(CAL['opt']['coef_cm'], sig_feat if fc else sig_raw)) / 100
        st = next((v for v in steps.values() if v['color'] == s['color'] and v['T'] == s['T']), None)
        checks.append(dict(sample_id=s['id'], sigma_recomputed=sig_raw, sigma_feature_file=sig_feat,
                           sigma_steps_json=st['sigma'] if st else None, pred_steps_json=st['pred_m'] if st else None,
                           abs_diff_recomputed_vs_feature=abs(sig_raw - sig_feat) if fc else None,
                           cov_max_rel_diff=float(np.max(np.abs(cov_raw - fc[0]) / np.maximum(np.abs(fc[0]), 1e-12))) if fc else None,
                           pred_m=pred, per_frame_csv_pred_m=float(s['per']['cadfds_m']) if s['per'] else None))
        gray_sig = fc[1] if fc else C.gray_sigma(img, m)
        zx, zy = zoom_window(m)
        Image.fromarray(cv2.cvtColor(cv2.resize(img, (512, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)).save(os.path.join(od, 'img', s['id'] + '.jpg'), quality=85)
        Image.fromarray(cv2.cvtColor(img[zy:zy + ZOOM, zx:zx + ZOOM], cv2.COLOR_BGR2RGB)).save(os.path.join(od, 'zoom', s['id'] + '_img.png'), optimize=True)
        to_png(L[:, ::STRIDE, ::STRIDE], os.path.join(od, 'planes', s['id'] + '_lap.png'), 'lap', m[::STRIDE, ::STRIDE])
        to_png(ch[:, ::STRIDE, ::STRIDE], os.path.join(od, 'planes', s['id'] + '_ch.png'), 'ch', m[::STRIDE, ::STRIDE])
        Image.fromarray((m[::STRIDE, ::STRIDE] * 255).astype(np.uint8), 'L').save(os.path.join(od, 'planes', s['id'] + '_mask.png'), optimize=True)
        to_png(L[:, zy:zy + ZOOM, zx:zx + ZOOM], os.path.join(od, 'zoom', s['id'] + '_lap.png'), 'lap', m[zy:zy + ZOOM, zx:zx + ZOOM])
        to_png(ch[:, zy:zy + ZOOM, zx:zx + ZOOM], os.path.join(od, 'zoom', s['id'] + '_ch.png'), 'ch', m[zy:zy + ZOOM, zx:zx + ZOOM])
        Image.fromarray((m[zy:zy + ZOOM, zx:zx + ZOOM] * 255).astype(np.uint8), 'L').save(os.path.join(od, 'zoom', s['id'] + '_mask.png'), optimize=True)
        heat_ref.append(np.abs(np.tensordot(W0, L[:, ::STRIDE, ::STRIDE], 1))[m[::STRIDE, ::STRIDE]])
        cov = fc[0] if fc else cov_raw
        out.append(dict(id=s['id'], color=s['color'], T=s['T'], gt_m=s['gt_m'], image=f"img/{s['id']}.jpg",
                        cov=[[float(x) for x in r] for r in cov], mask_pixels=int(m.sum()), zoom_xy=[zx, zy],
                        formal=dict(weights=list(W0), sigma=round(sig_feat if fc else sig_raw, 5), pred_m=round(pred, 4), err_m=round(pred - s['gt_m'], 4)),
                        gray=dict(sigma=round(gray_sig, 5), pred_m=round(float(np.polyval(CAL['gray']['coef_cm'], gray_sig)) / 100, 4))))
    vmax_heat = float(np.percentile(np.concatenate(heat_ref), 99.5))
    meta = dict(
        generated=time.strftime('%Y-%m-%d %H:%M'), generator='CA-DFDS-finals/scripts/export_web_supplement.py',
        channels=['J', 'a_c', 'b_c'],
        pipeline=('3x3 Gaussian (cv2.GaussianBlur, uint8) -> sRGB -> XYZ -> CIECAM02 (colour-science 0.4.6 XYZ_to_CIECAM02; '
                  'D65 white, L_A = 2000/pi*0.2, Y_b = 20, Average surround) -> J, a_c = C cos h, b_c = C sin h -> '
                  'cv2.Laplacian ksize=3 on each channel (float64) -> fused response R = w_J*L_J + w_ac*L_ac + w_bc*L_bc -> '
                  'sigma = population std of R inside the mask -> d_cm = c2*sigma^2 + c1*sigma + c0'),
        source_functions=['cadfds_core.ciecam_channels', 'cadfds_core.laplacian_cov', 'cadfds_core.sigma_eq5', 'reoptimize.py (weight constraints)'],
        fuse_then_std=True, sigma_formula='sigma(w) = sqrt(w^T Σ w), Σ = 3x3 population covariance of (L_J, L_ac, L_bc) inside the mask at full resolution',
        weight_constraints='each weight in [0, 1] and w_J + w_ac + w_bc = 1 (reoptimize.py: SLSQP, bounds (0,1), equality sum = 1)',
        formal_weights=list(W0), calibration=dict(coef_cm=CAL['opt']['coef_cm'], r2=CAL['opt']['r2'], sigma_range=CAL['opt']['sigma_range'],
                                                  note='fitted with the formal weights on the white+gray+black calibration set (1.0–7.0 m)'),
        gray=dict(method='cadfds_core.gray_sigma: 3x3 Gaussian -> cv2 BGR2GRAY (0.299R+0.587G+0.114B) -> Laplacian -> std in mask', coef_cm=CAL['gray']['coef_cm']),
        preview=dict(stride=STRIDE, size=[512, 384], note='every 4th pixel of the full-resolution response (exact samples); heat maps are display only, sigma always uses Σ'),
        zoom=dict(size=ZOOM, note='full-resolution window at the lower-left of the mask bounding box (tail light / bumper edge)'),
        lap_scale=LAP_SCALE, lap_encoding='PNG RGB = round(L / lap_scale) + 128, clipped to [1, 255]', ch_range=CH_RANGE,
        heat_vmax=vmax_heat, heat_note='|R| shown on a fixed scale (99.5th percentile of the formal-weight |R| over all 48 samples)')
    json.dump(dict(meta=meta, samples=out), open(os.path.join(od, 'samples.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    d = [c['abs_diff_recomputed_vs_feature'] for c in checks if c['abs_diff_recomputed_vs_feature'] is not None]
    json.dump(dict(note='Reproduction of the formal sigma / distance with the original weights. recomputed = this script from the raw PNG + mask '
                        '(cadfds_core, CPU float64); feature_file = features/test_<color>.npz used for all published numbers; '
                        'steps_json = results/demo/C-C1_input_output/steps.json (red 1.2/3.7/6.7 m).',
                   tolerance='|Δσ| < 1e-6 (float64 rounding)', max_abs_sigma_diff=max(d), n=len(checks), checks=checks),
              open(os.path.join(od, 'baseline.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'weights: {len(out)} samples, max |Δσ| {max(d):.2e}', flush=True)


def main():
    S, miss = samples()
    os.makedirs(OUT, exist_ok=True)
    rows = export_masks(S, miss)
    inventory(rows, miss, alignment_evidence())
    print(f'masks: {len(rows)} matched, {len(miss)} missing', flush=True)
    if not a.skip_weights:
        export_weights(S)


if __name__ == '__main__':
    main()
