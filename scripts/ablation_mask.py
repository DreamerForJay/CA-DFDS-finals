# -*- coding: utf-8 -*-
"""Does segmentation help? (issue #13) — sharpness region ablation.

Region over which σ is computed (same images, same white+gray+black calibration, each region calibrated separately):
  A  whole image (no segmentation)
  B  bounding box of the hand-drawn mask (rectangle, includes background/road inside the box)
  C  hand-drawn mask (paper setting)
Methods: CA-DFDS (paper weights, σ = sqrt(wᵀΣw), GPU CIECAM02 = cadfds_core to 1e-13) and grayscale Laplacian
(cadfds_core.gray_sigma definition). Curve: per-distance mean over the 3 calibration colours, quadratic (build_calibrations.py).
Test: 480 images (red/green/blue/black × T01–T12 × 10).
Output: results/ablation_mask.csv (+ _per_image.csv), results/fig_13_mask_region.png, results/fig_13_mask_rmse.png
Usage (repo root): ../.venv/Scripts/python.exe scripts/ablation_mask.py
"""
import os, sys, csv, json, time
import numpy as np
import cv2
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cadfds_core as C
from cadfds_gpu import CIECAM02GPU

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
DS = 'Test_dataset_Focus1500cm_f1.4_f22.0'
TEST_MASK = os.path.join(DATA, 'firetruck_black', DS + '_mask')
CAL_MASK = os.path.join(DATA, 'training', 'Training_dataset_mask')
W = np.array(C.W_OPT)
REG = ['A', 'B', 'C']
REG_ZH = {'A': '整張影像（不分割）', 'B': '車輛外框', 'C': '分割遮罩（論文）'}
G = CIECAM02GPU()


def regions(m):
    ys, xs = np.nonzero(m)
    box = np.zeros_like(m); box[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return {'A': np.ones_like(m), 'B': box, 'C': m}


def feats(img, m):
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    ch = G.channels(torch.from_numpy(np.ascontiguousarray(blur[..., ::-1])).to(G.dev))
    g = cv2.Laplacian(cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY).astype(np.float64), cv2.CV_64F, ksize=3)
    out = {}
    for k, r in regions(m).items():
        cov = G.laplacian_cov(ch, torch.from_numpy(r).to(G.dev)).double().cpu().numpy()
        out[f'cadfds_{k}'] = float(np.sqrt(W @ cov @ W)); out[f'gray_{k}'] = float(g[r].std())
    return out


def collect(kind):
    rows = []
    cols = ('white', 'gray', 'black') if kind == 'cal' else ('red', 'green', 'blue', 'black')
    for c in cols:
        base = os.path.join(DATA, 'training', f'firetruck_{c}', DS) if kind == 'cal' else os.path.join(DATA, f'firetruck_{c}', DS)
        for p, t, d in C.discover(base):
            mp = C.find_mask([CAL_MASK if kind == 'cal' else TEST_MASK], t)
            if mp is None:
                continue
            img = C.imread(p)
            rows.append(dict(color=c, t=t, gt=d / 100, path=p, **feats(img, C.load_mask(mp, img.shape))))
    return rows


def fit(cal, key):
    X, Y = [], []
    for c in {r['color'] for r in cal}:
        for d in sorted({r['gt'] for r in cal}):
            x = [r[key] for r in cal if r['color'] == c and r['gt'] == d]
            if x:
                X.append(np.mean(x)); Y.append(d)
    co = np.polyfit(X, Y, 2); pred = np.polyval(co, X)
    return co, float(1 - ((np.array(Y) - pred) ** 2).sum() / ((np.array(Y) - np.mean(Y)) ** 2).sum())


def main():
    t0 = time.time()
    cal = collect('cal'); print(f'cal {len(cal)} {time.time() - t0:.0f}s', flush=True)
    te = collect('test'); print(f'test {len(te)} {time.time() - t0:.0f}s', flush=True)
    assert len(te) == 480
    gt = np.array([r['gt'] for r in te]); near = gt <= 3.7
    out, curves, per = [], {}, {}
    for meth in ('cadfds', 'gray'):
        for k in REG:
            key = f'{meth}_{k}'; co, r2 = fit(cal, key); curves[key] = co
            p = np.polyval(co, [r[key] for r in te]); per[key] = p; e = p - gt
            out.append(dict(method='CA-DFDS' if meth == 'cadfds' else 'grayscale', region=k, region_zh=REG_ZH[k],
                            rmse_m=round(float(np.sqrt(np.mean(e ** 2))), 4), rmse_near_le3_7_m=round(float(np.sqrt(np.mean(e[near] ** 2))), 4),
                            rmse_far_gt3_7_m=round(float(np.sqrt(np.mean(e[~near] ** 2))), 4), bias_m=round(float(e.mean()), 4), calib_r2=round(r2, 4),
                            coef_m=' '.join(f'{c:.6g}' for c in co)))
    with open(os.path.join(ROOT, 'results', 'ablation_mask.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    with open(os.path.join(ROOT, 'results', 'ablation_mask_per_image.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh); keys = [f'{m}_{k}' for m in ('cadfds', 'gray') for k in REG]
        w.writerow(['color', 't', 'gt_m'] + [f'{k}_sigma' for k in keys] + [f'{k}_pred_m' for k in keys] + ['path'])
        for i, r in enumerate(te):
            w.writerow([r['color'], r['t'], r['gt']] + [round(r[k], 5) for k in keys] + [round(float(per[k][i]), 4) for k in keys] + [r['path']])
    for o in out:
        print(o['method'], o['region'], o['rmse_m'], o['rmse_near_le3_7_m'], o['rmse_far_gt3_7_m'], o['calib_r2'])
    # ---- figures
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial']; plt.rcParams['font.size'] = 12
    # fig 1: red 3.7 m (T06 shot01) with the three regions + each region's estimate
    i = next(j for j, r in enumerate(te) if r['color'] == 'red' and r['t'] == 6 and r['path'].endswith('shot01.png'))
    img = cv2.cvtColor(C.imread(te[i]['path']), cv2.COLOR_BGR2RGB); m = C.load_mask(C.find_mask([TEST_MASK], 6), img.shape)
    R = regions(m)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, k in zip(axes, REG):
        v = img.copy().astype(float); v[~R[k]] *= 0.35
        ax.imshow(v.astype(np.uint8)); ax.axis('off')
        cs, _ = cv2.findContours(R[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color='#B03A2E' if k == 'C' else '#F2C14E', lw=2.5)
        pc, pg = per[f'cadfds_{k}'][i], per[f'gray_{k}'][i]
        ax.set_title(f'{k}　{REG_ZH[k]}', fontsize=14, color='#B03A2E' if k == 'C' else '#222')
        ax.text(0.02, 0.04, f'CA-DFDS（本研究）{pc:.2f} m（誤差 {pc - 3.7:+.2f}）\n灰階拉普拉斯 {pg:.2f} m（誤差 {pg - 3.7:+.2f}）',
                transform=ax.transAxes, fontsize=11.5, color='white', va='bottom', bbox=dict(facecolor='black', alpha=.65, pad=6, lw=0))
    fig.suptitle('計算清晰度的區域：紅色消防車，真實距離 3.70 m', fontsize=15)
    fig.text(0.01, 0.0, 'CARLA；各區域各自以白／灰／黑校正集重新擬合校正曲線（scripts/ablation_mask.py）', fontsize=10, color='#555')
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'fig_13_mask_region.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    # fig 2: RMSE bars
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, (col, ttl) in zip(axes, [('rmse_m', '整體（480 張）'), ('rmse_near_le3_7_m', '近距離 ≤ 3.7 m'), ('rmse_far_gt3_7_m', '遠距離 > 3.7 m')]):
        x = np.arange(3); wd = 0.38
        for j, (meth, lab, cl) in enumerate([('CA-DFDS', 'CA-DFDS（本研究）', '#B03A2E'), ('grayscale', '灰階拉普拉斯', '#8C8C8C')]):
            v = [next(o[col] for o in out if o['method'] == meth and o['region'] == k) for k in REG]
            b = ax.bar(x + (j - .5) * wd, v, wd, color=cl, label=lab)
            for rect, val in zip(b, v):
                ax.text(rect.get_x() + rect.get_width() / 2, val, f'{val:.2f}', ha='center', va='bottom', fontsize=10)
        ax.set_xticks(x); ax.set_xticklabels(['A 整張影像', 'B 車輛外框', 'C 分割遮罩']); ax.set_title(ttl); ax.grid(axis='y', alpha=.3)
    axes[0].set_ylabel('RMSE (m)'); axes[0].legend(fontsize=10)
    fig.text(0.01, -0.03, 'CARLA 紅綠藍黑 × 1.2–6.7 m × 10 張 = 480 張；三種區域各自以白／灰／黑校正集校正；遮罩 = 手繪', fontsize=10, color='#555')
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'fig_13_mask_rmse.png'), dpi=300, bbox_inches='tight', facecolor='white')
    json.dump(dict(results=out, example=dict(image=te[i]['path'], gt_m=3.7, pred={k: round(float(per[k][i]), 4) for k in per})),
              open(os.path.join(ROOT, 'results', 'ablation_mask_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
