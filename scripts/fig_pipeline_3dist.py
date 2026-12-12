# -*- coding: utf-8 -*-
"""White-background inference pipeline for 3 distances + calibration curve with the samples (issue #15, slides).

Samples = C-C1 (red fire truck, T01 1.2 m / T06 3.7 m / T12 6.7 m, shot 01, hand masks). Computed with cadfds_core
(CPU, same functions as the published features), paper weights, curve `opt` in results/calibration_methods.json.
  fig_15_pipeline_3dist.png       rows = distances; columns = input → mask → J → a_c → b_c → weighted |Laplacian| → σ / estimate
                                  J, a_c, b_c and the sharpness map use ONE fixed colour range for all three rows
  fig_15_curve_with_samples.png   calibration points (white/gray/black, per-distance mean σ) + quadratic curve + the 3 samples
Usage: .venv-cadfds/Scripts/python.exe scripts/fig_pipeline_3dist.py
"""
import os, sys, json
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cadfds_core as C
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
DS = 'Test_dataset_Focus1500cm_f1.4_f22.0'
MASK = os.path.join(DATA, 'firetruck_black', DS + '_mask')
CAL = json.load(open(os.path.join(ROOT, 'results', 'calibration_methods.json'), encoding='utf-8'))
W = np.array(CAL['opt']['weights']); CO = CAL['opt']['coef_cm']
RED = '#B03A2E'
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial']; plt.rcParams['font.size'] = 12
SAMPLES = [(1, 1.2), (6, 3.7), (12, 6.7)]


def sample(t, d):
    p = os.path.join(DATA, 'firetruck_red', DS, f'T{t:02d}', 'R', f'D{d}_shot01.png')
    img = C.imread(p); m = C.load_mask(C.find_mask([MASK], t), img.shape)
    J, ac, bc = C.ciecam_channels(img)
    L = [cv2.Laplacian(x, cv2.CV_64F, ksize=3) for x in (J, ac, bc)]
    sharp = np.abs(W[0] * L[0] + W[1] * L[1] + W[2] * L[2])
    sigma = C.sigma_eq5(C.laplacian_cov(img, m), W)
    return dict(t=t, gt=d, path=p, img=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), m=m, J=J, ac=ac, bc=bc, sharp=sharp,
                sigma=float(sigma), pred=float(np.polyval(CO, sigma)) / 100)


def small(a, interp=cv2.INTER_AREA):
    return cv2.resize(a, (512, 384), interpolation=interp)


def colored(x, m, lo, hi, cmap):
    v = np.clip((small(x.astype(np.float32)) - lo) / (hi - lo), 0, 1)
    rgb = plt.get_cmap(cmap)(v)[..., :3]
    mm = small(m.astype(np.uint8), cv2.INTER_NEAREST) > 0
    rgb[~mm] = 1.0                                     # outside the mask: white
    return rgb


def pipeline(S):
    vmax = float(np.percentile(np.concatenate([s['sharp'][s['m']] for s in S]), 99))   # common sharpness range for all rows
    cols = ['輸入（f/1.4）', '車輛遮罩', '明度 J', '色度 a$_c$', '色度 b$_c$', '加權拉普拉斯清晰度']
    fig, axes = plt.subplots(3, 7, figsize=(16, 7), gridspec_kw=dict(width_ratios=[1] * 6 + [0.85]))
    for i, s in enumerate(S):
        mm = small(s['m'].astype(np.uint8), cv2.INTER_NEAREST) > 0
        ov = small(s['img']).astype(float) / 255; ov[~mm] = ov[~mm] * 0.25 + 0.75 * 1.0
        ims = [small(s['img']), ov, colored(s['J'], s['m'], 0, 100, 'viridis'), colored(s['ac'], s['m'], -50, 50, 'RdBu_r'),
               colored(s['bc'], s['m'], -50, 50, 'RdBu_r'), colored(np.sqrt(s['sharp'] / vmax), s['m'], 0, 1, 'inferno')]
        for j, a in enumerate(ims):
            ax = axes[i, j]; ax.imshow(a); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#bbbbbb')
            if i == 0:
                ax.set_title(cols[j], fontsize=13, color=RED if j == 5 else '#222')
        axes[i, 0].set_ylabel(f'真實 {s["gt"]:.1f} m', fontsize=14)
        ax = axes[i, 6]; ax.axis('off')
        ax.text(0.05, 0.62, f'σ = {s["sigma"]:.2f}', fontsize=17, transform=ax.transAxes)
        ax.text(0.05, 0.34, f'估測 {s["pred"]:.2f} m', fontsize=17, color=RED, fontweight='bold', transform=ax.transAxes)
        ax.text(0.05, 0.12, f'誤差 {s["pred"] - s["gt"]:+.2f} m', fontsize=13, color='#555', transform=ax.transAxes)
    axes[0, 6].set_title('σ → 校正曲線 → 距離', fontsize=13, color=RED)
    for j in range(5):              # arrows between columns (row 0)
        fig.add_artist(ConnectionPatch((1.0, 1.08), (0.0, 1.08), 'axes fraction', 'axes fraction', axesA=axes[0, j], axesB=axes[0, j + 1],
                                       arrowstyle='-|>', color='#888', lw=1.2, mutation_scale=12))
    fig.text(0.01, 0.005, f'CA-DFDS（本研究）：CARLA 紅色消防車 shot 01，手繪遮罩；遮罩外為白色。J 0–100、a_c／b_c −50–50、清晰度 0–{vmax:.1f}（平方根色階）三列共用同一色階，'
             f'越遠越清晰（對焦 15 m）。權重 ({W[0]:.4f}, {W[1]:.4f}, {W[2]:.4f})。', fontsize=10, color='#555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(ROOT, 'results', 'fig_15_pipeline_3dist.png'), dpi=300, facecolor='white'); plt.close(fig)
    return vmax


def curve(S):
    pts = {}
    for c, col, mk in (('white', '#bbbbbb', 'o'), ('gray', '#7f7f7f', 's'), ('black', '#222222', '^')):
        z = np.load(os.path.join(ROOT, 'features', f'cal_{c}.npz'), allow_pickle=True)
        s_ = C.sigma_eq5(z['cov'], W); d = z['dist_cm'] / 100
        ds = np.unique(d); pts[c] = (np.array([s_[d == x].mean() for x in ds]), ds, col, mk)
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    for c, (x, y, col, mk) in pts.items():
        ax.scatter(x, y, color=col, marker=mk, s=42, edgecolor='#444', lw=.6, label={'white': '校正點：白色車', 'gray': '校正點：灰色車', 'black': '校正點：黑色車'}[c], zorder=3)
    xs = np.linspace(min(v[0].min() for v in pts.values()) * 0.95, max(v[0].max() for v in pts.values()) * 1.02, 200)
    ax.plot(xs, np.polyval(CO, xs) / 100, color='#555', lw=2, label=f'二次校正曲線（R² {CAL["opt"]["r2"]:.3f}）')
    for s in S:
        ax.plot([s['sigma'], s['sigma']], [0, s['pred']], ls='--', color=RED, lw=1.2)
        ax.plot([0, s['sigma']], [s['pred'], s['pred']], ls='--', color=RED, lw=1.2)
        ax.scatter([s['sigma']], [s['pred']], color=RED, s=110, zorder=5, edgecolor='white', lw=1.5)
        ax.annotate(f'真實 {s["gt"]:.1f} m → 估測 {s["pred"]:.2f} m', (s['sigma'], s['pred']), xytext=(14, -34), textcoords='offset points', fontsize=11,
                    color=RED, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=RED, lw=0.8, alpha=0.95), zorder=6)
    ax.scatter([], [], color=RED, s=80, label='CA-DFDS（本研究）紅色車三個樣本')
    ax.set_xlim(0, xs.max() * 1.05); ax.set_ylim(0, 8)
    ax.set_xlabel('清晰度 σ（遮罩內加權拉普拉斯標準差）'); ax.set_ylabel('距離 (m)'); ax.grid(alpha=.3); ax.legend(fontsize=10, loc='lower right', framealpha=0.95)
    ax.set_title('校正曲線：清晰度 σ → 距離')
    fig.text(0.01, -0.02, '校正點 = 白／灰／黑消防車 1.0–7.0 m 每距離 10 張的平均 σ（results/calibration_methods.json `opt`）；紅點為紅色車（不在校正集）。',
             fontsize=9.5, color='#555')
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'fig_15_curve_with_samples.png'), dpi=300, bbox_inches='tight', facecolor='white'); plt.close(fig)


def main():
    S = [sample(t, d) for t, d in SAMPLES]
    vmax = pipeline(S); curve(S)
    steps = json.load(open(os.path.join(ROOT, 'results', 'demo', 'C-C1_input_output', 'steps.json'), encoding='utf-8'))
    out = [dict(gt_m=s['gt'], sigma=round(s['sigma'], 4), pred_m=round(s['pred'], 4), steps_json_sigma=steps[f'{s["gt"]:.1f}m']['sigma'],
                steps_json_pred_m=steps[f'{s["gt"]:.1f}m']['pred_m'], image=s['path']) for s in S]
    json.dump(dict(samples=out, sharpness_vmax=vmax), open(os.path.join(ROOT, 'results', 'fig_15_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
