# -*- coding: utf-8 -*-
"""Exposure normalisation for CA-DFDS (issue #3).

Perturbation = RESULTS supplement Q / scripts/m78_vehicle_failure.py: image gain G applied in LINEAR light, clipped
(G = 0.5, 0.7, 1.4, 2.0; plus 1.0 = original), fire truck red + black test sets, hand masks (240 images per gain).
Methods (each gets its own quadratic curve, fitted on the UNPERTURBED calibration set white+gray+black processed the same way):
  N0     baseline: σ = sqrt(wᵀΣw) inside the mask (paper weights)
  N1     σ / mean J inside the mask  (J = CIECAM02 lightness)
  N1g    σ / mean gray inside the mask (0–255)
  N2     gain correction: scale the image in linear light so that the median linear luminance inside the mask is 0.18,
         then σ (= percentile normalisation in linear light; cannot recover clipped pixels)
  N3     σ over unsaturated pixels only: mask minus pixels with any channel ≥ 250, dilated by 1 px (Laplacian support)
  N2+N3  both
  N4     gain correction estimated from the BACKGROUND (outside the mask dilated by 51 px): scale the image in linear light so
         that the median background luminance equals the calibration-set reference (exposure is a whole-frame property,
         whereas the car's own brightness depends on its colour)
  N4+N3  N4 then N3
  N5     known gain (e.g. exposure time × ISO read from the camera): invert the gain exactly in linear light (clipped pixels
         stay clipped) — upper bound for metadata-based correction
Computed with cadfds_gpu (GPU CIECAM02, float64; identical to cadfds_core).
Output: results/exposure_norm.csv (method × gain × colour), results/exposure_norm_summary.json, results/exposure_norm.png
Usage (repo root): ../.venv/Scripts/python.exe scripts/exposure_norm.py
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
GAINS = [1.0, 0.5, 0.7, 1.4, 2.0]
METHODS = ['N0', 'N1', 'N1g', 'N2', 'N3', 'N2+N3', 'N4', 'N4+N3', 'N5', 'N5+N3']
BG_REF = None      # median background linear luminance of the calibration set (set in main)
v = np.arange(256) / 255.0
DEC = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def gain_lut(g):
    lin = np.clip(DEC * g, 0, 1)
    return np.round(255 * np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)).astype(np.uint8)


G = CIECAM02GPU()


def cov_mean(img, m):
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    ch = G.channels(torch.from_numpy(np.ascontiguousarray(blur[..., ::-1])).to(G.dev))
    mt = torch.from_numpy(m).to(G.dev)
    return G.laplacian_cov(ch, mt).double().cpu().numpy(), float(ch[0][mt].mean())


def bg_lum(img, m):
    """median linear luminance of the background; when the car fills the frame (< 2 % background, 1.0–1.2 m) fall back to
    the whole frame — that image then has no exposure reference independent of the car."""
    bg = cv2.dilate(m.astype(np.uint8), np.ones((51, 51), np.uint8)) == 0
    lin = DEC[img[::4, ::4]]; b_ = bg[::4, ::4]
    Y = 0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]
    return float(np.median(Y[b_])) if b_.mean() >= 0.02 else float(np.median(Y))


def bg_fallback(m):
    return bool((cv2.dilate(m.astype(np.uint8), np.ones((51, 51), np.uint8)) == 0)[::4, ::4].mean() < 0.02)


def sig_masked(ci, cm, sat_excl):
    if sat_excl:
        sat = cv2.dilate((ci >= 250).any(-1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        cm = cm & ~sat
    return float(np.sqrt(W @ cov_mean(ci, cm)[0] @ W)) if cm.sum() > 200 else np.nan


def features(img, m, gain=1.0):
    out = {}
    if BG_REF is not None:
        k4 = BG_REF / max(bg_lum(img, m), 1e-6)
        c4, m4 = C.crop_to_mask(cv2.LUT(img, gain_lut(k4)), m, pad=8)
        out['N4'] = sig_masked(c4, m4, False); out['N4+N3'] = sig_masked(c4, m4, True); out['k4'] = k4
        c5, m5 = C.crop_to_mask(cv2.LUT(img, gain_lut(1.0 / gain)) if gain != 1.0 else img, m, pad=8)
        out['N5'] = sig_masked(c5, m5, False); out['N5+N3'] = sig_masked(c5, m5, True)
    ci, cm = C.crop_to_mask(img, m, pad=8)
    cov, mj = cov_mean(ci, cm)
    s0 = float(np.sqrt(W @ cov @ W))
    gray = cv2.cvtColor(ci, cv2.COLOR_BGR2GRAY)[cm].mean()
    out['N0'] = s0; out['N1'] = 100 * s0 / max(mj, 1e-6); out['N1g'] = 255 * s0 / max(gray, 1e-6)
    sat = cv2.dilate((ci >= 250).any(-1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    m3 = cm & ~sat
    out['sat_frac'] = float(1 - m3.sum() / cm.sum())
    out['N3'] = float(np.sqrt(W @ cov_mean(ci, m3)[0] @ W)) if m3.sum() > 200 else np.nan
    lin = DEC[ci]; Y = (0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2])[cm]
    k = 0.18 / max(float(np.median(Y)), 1e-6)
    cn = cv2.LUT(ci, gain_lut(k))
    out['N2'] = float(np.sqrt(W @ cov_mean(cn, cm)[0] @ W))
    satn = cv2.dilate((cn >= 250).any(-1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    m23 = cm & ~satn
    out['N2+N3'] = float(np.sqrt(W @ cov_mean(cn, m23)[0] @ W)) if m23.sum() > 200 else np.nan
    return out


def per_dist_fit(rows, meth):
    X, Y = [], []
    for c in {r['color'] for r in rows}:
        for d in sorted({r['gt'] for r in rows if r['color'] == c}):
            x = [r[meth] for r in rows if r['color'] == c and r['gt'] == d and np.isfinite(r[meth])]
            if x:
                X.append(np.mean(x)); Y.append(d)
    return np.polyfit(X, Y, 2), (min(X), max(X))


def plot(tab):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial']; plt.rcParams['font.size'] = 12
    fig, ax = plt.subplots(figsize=(11, 5))
    xs = sorted(GAINS)
    lab = {'N0': 'CA-DFDS（未正規化）', 'N1': 'N1 σ ÷ 平均 J', 'N1g': 'N1g σ ÷ 平均灰階', 'N2': 'N2 線性光增益校正',
           'N3': 'N3 排除飽和像素', 'N2+N3': 'N2＋N3', 'N4': 'N4 以背景亮度估計增益', 'N4+N3': 'N4＋N3', 'N5': 'N5 已知曝光值（相機參數）', 'N5+N3': 'N5＋N3'}
    sty = {'N0': ('#B03A2E', '-', 'o'), 'N1': ('#5B7DB1', '--', 's'), 'N1g': ('#8DA9D4', '--', 'v'), 'N2': ('#2E7D4F', '-', 'D'),
           'N3': ('#C98A2B', ':', '^'), 'N2+N3': ('#6B4C9A', '-', 'P'), 'N4': ('#111111', '-', 'X'), 'N4+N3': ('#555555', '--', 'x'),
           'N5': ('#17becf', '-', '*'), 'N5+N3': ('#0e7c86', ':', '*')}
    for k in METHODS:
        c, ls, mk = sty[k]
        ax.plot(xs, [tab[k][str(g)] for g in xs], color=c, ls=ls, marker=mk, lw=2.6 if k in ('N0', 'N4') else 1.5, label=lab[k])
    ax.set_xscale('log', base=2); ax.set_xticks(xs); ax.set_xticklabels([f'×{g:g}' for g in xs])
    ax.set_xlabel('曝光倍率（線性光）'); ax.set_ylabel('RMSE (m)'); ax.grid(alpha=.3); ax.legend(fontsize=10, loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax.set_title('曝光變化下的 CA-DFDS 誤差：各種正規化方法')
    fig.text(0.01, -0.03, 'CARLA 消防車紅＋黑 × 1.2–6.7 m × 10 張 = 每個倍率 240 張（手繪遮罩）；各方法的校正曲線都在未擾動的白／灰／黑校正集重新擬合',
             fontsize=9, color='#555')
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'exposure_norm.png'), dpi=300, bbox_inches='tight', facecolor='white')


def main():
    global BG_REF
    t0 = time.time()
    refs = []
    for c in ('white', 'gray', 'black'):
        for p, t, d in C.discover(os.path.join(DATA, 'training', f'firetruck_{c}', DS)):
            mp = C.find_mask([CAL_MASK], t)
            if mp is not None:
                img = C.imread(p); refs.append(bg_lum(img, C.load_mask(mp, img.shape)))
    BG_REF = float(np.median(refs))
    print(f'background reference {BG_REF:.4f} (calibration set, IQR {np.percentile(refs, 25):.4f}–{np.percentile(refs, 75):.4f})', flush=True)
    cal = []
    for c in ('white', 'gray', 'black'):
        for p, t, d in C.discover(os.path.join(DATA, 'training', f'firetruck_{c}', DS)):
            mp = C.find_mask([CAL_MASK], t)
            if mp is None:
                continue
            img = C.imread(p)
            cal.append(dict(color=c, gt=d / 100, **features(img, C.load_mask(mp, img.shape))))
    print(f'calibration {len(cal)} images {time.time() - t0:.0f}s', flush=True)
    curves = {k: per_dist_fit(cal, k) for k in METHODS}
    cal_fit = {}
    for k in METHODS:      # how well each feature is explained by distance on the calibration set (per image)
        e = np.array([np.polyval(curves[k][0], r[k]) - r['gt'] for r in cal if np.isfinite(r[k])])
        gt = np.array([r['gt'] for r in cal if np.isfinite(r[k])])
        cal_fit[k] = dict(rmse_m=round(float(np.sqrt(np.mean(e ** 2))), 4), r2=round(float(1 - (e ** 2).sum() / ((gt - gt.mean()) ** 2).sum()), 4))
    print('calibration fit', cal_fit, flush=True)
    rows = []
    for gn in GAINS:
        lut = gain_lut(gn)
        for c in ('red', 'black'):
            for p, t, d in C.discover(os.path.join(DATA, f'firetruck_{c}', DS)):
                mp = C.find_mask([TEST_MASK], t)
                if mp is None:
                    continue
                img = C.imread(p)
                if gn != 1.0:
                    img = cv2.LUT(img, lut)
                f = features(img, C.load_mask(mp, img.shape), gn)
                r = dict(gain=gn, color=c, t=t, gt=d / 100, sat_frac=round(f['sat_frac'], 4), k4=round(f['k4'], 4),
                         bg_fallback=bg_fallback(C.load_mask(mp, img.shape)))
                for k in METHODS:
                    r[k] = float(np.polyval(curves[k][0], f[k])) if np.isfinite(f[k]) else np.nan
                rows.append(r)
        print(f'gain {gn} done {time.time() - t0:.0f}s', flush=True)
    out = []
    for k in METHODS:
        for gn in GAINS:
            for c in ('red', 'black', 'both'):
                sel = [r for r in rows if r['gain'] == gn and (c == 'both' or r['color'] == c)]
                e = np.array([r[k] - r['gt'] for r in sel]); ok = np.isfinite(e)
                out.append(dict(method=k, gain=gn, color=c, n=len(sel), n_valid=int(ok.sum()),
                                rmse_m=round(float(np.sqrt(np.mean(e[ok] ** 2))), 4), bias_m=round(float(e[ok].mean()), 4),
                                sat_frac_mean=round(float(np.mean([r['sat_frac'] for r in sel])), 4)))
    with open(os.path.join(ROOT, 'results', 'exposure_norm.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    tab = {k: {str(gn): next(o['rmse_m'] for o in out if o['method'] == k and o['gain'] == gn and o['color'] == 'both') for gn in GAINS} for k in METHODS}
    for k in METHODS:
        tab[k]['mean_perturbed'] = round(float(np.mean([tab[k][str(g)] for g in GAINS if g != 1.0])), 4)
    k4 = {str(gn): round(float(np.median([r['k4'] for r in rows if r['gain'] == gn])), 4) for gn in GAINS}
    nfb = int(sum(r['bg_fallback'] for r in rows if r['gain'] == 1.0))
    tab_nofb = {k: {str(gn): round(float(np.sqrt(np.nanmean([(r[k] - r['gt']) ** 2 for r in rows if r['gain'] == gn and not r['bg_fallback']]))), 4)
                    for gn in GAINS} for k in METHODS}
    json.dump(dict(rmse_both_colors=tab, calibration_fit=cal_fit, background_reference=BG_REF, n4_estimated_correction_median=k4,
                   bg_fallback_images_per_gain=nfb, rmse_excluding_full_frame_images=tab_nofb, curves={k: dict(coef_m=[float(x) for x in v[0]], x_range=list(map(float, v[1]))) for k, v in curves.items()},
                   n_per_gain=240, note='RMSE in m; red + black test sets, T01–T12 × 10 shots, hand masks; curves fitted on the unperturbed calibration set'),
              open(os.path.join(ROOT, 'results', 'exposure_norm_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    plot(tab)
    print(json.dumps(tab, indent=1))


if __name__ == '__main__':
    if '--plot-only' in sys.argv:       # redraw from results/exposure_norm_summary.json
        plot(json.load(open(os.path.join(ROOT, 'results', 'exposure_norm_summary.json'), encoding='utf-8'))['rmse_both_colors'])
    else:
        main()
