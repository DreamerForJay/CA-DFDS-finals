# -*- coding: utf-8 -*-
"""Measured sharpness vs distance for different focus settings — defocus ambiguity (issue #16).

σ = CA-DFDS sharpness (CIECAM02 Laplacian, paper weights, inside the mask), f/1.4 single image (R folder), mean over shots.
Data A (existing, paper Table 6 sets; white/light fire truck, hand masks, 1.0–7.0 m / 1.2–6.7 m):
   <DATA>/firetruck/{Training,Test}_dataset_Focus700cm…, …Focus1000cm…  and  <DATA>/training/firetruck_white/…Focus1500cm…
Data B (new, 2026-12-12, scripts/gen_multivehicle.py --focus): white fire truck, focus 7 m and 15 m, 1–13 m every 1 m, 3 shots,
   exact CARLA instance masks → shows the far side of the 7 m focus plane, which data A does not cover.
Output: results/focus_sigma.csv, results/fig_16_sigma_vs_dist_focus.png, results/fig_16_ambiguity_pair.png
Usage: python scripts/focus_sigma.py   (CPU, colour-science env; ~5 min)
"""
import os, sys, csv, glob, json
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cadfds_core as C
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
W = np.array(C.W_OPT)
RED = '#B03A2E'
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial']; plt.rcParams['font.size'] = 12
SETS = [  # (label, focus_m, data source, image dir, mask dir(s))
    ('A', 7, '既有資料（論文表 6，訓練集）', os.path.join(DATA, 'firetruck', 'Training_dataset_Focus700cm_f1.4_f22'), [os.path.join(DATA, 'firetruck', 'Training_dataset_Focus700cm_f1.4_f22_mask')]),
    ('A', 7, '既有資料（論文表 6，測試集）', os.path.join(DATA, 'firetruck', 'Test_dataset_Focus700cm_f1.4_f22'), [os.path.join(DATA, 'firetruck', 'Test_dataset_Focus700cm_f1.4_f22_mask')]),
    ('A', 10, '既有資料（論文表 6，訓練集）', os.path.join(DATA, 'firetruck', 'Training_dataset_Focus1000cm_f1.4_f22.0'), [os.path.join(DATA, 'firetruck', 'Training_dataset_Focus1000cm_f1.4_f22.0_mask')]),
    ('A', 10, '既有資料（論文表 6，測試集）', os.path.join(DATA, 'firetruck', 'Test_dataset_Focus1000cm_f1.4_f22.0'), [os.path.join(DATA, 'firetruck', 'Test_dataset_Focus1000cm_f1.4_f22.0_mask')]),
    ('A', 15, '既有資料（論文校正集，白色車）', os.path.join(DATA, 'training', 'firetruck_white', 'Test_dataset_Focus1500cm_f1.4_f22.0'), [os.path.join(DATA, 'training', 'Training_dataset_mask')]),
    ('B', 7, '新渲染 1–13 m', os.path.join(DATA, 'multivehicle', 'focus700_firetruck_white', 'Test_dataset_Focus700cm_f1.4_f22.0'), [os.path.join(DATA, 'multivehicle', 'focus700_firetruck_white', 'Test_dataset_Focus700cm_f1.4_f22.0_mask')]),
    ('B', 15, '新渲染 1–13 m', os.path.join(DATA, 'multivehicle', 'focus1500_firetruck_white', 'Test_dataset_Focus1500cm_f1.4_f22.0'), [os.path.join(DATA, 'multivehicle', 'focus1500_firetruck_white', 'Test_dataset_Focus1500cm_f1.4_f22.0_mask')]),
]


def main():
    rows = []
    for lab, focus, src, base, masks in SETS:
        for p, t, d in C.discover(base):
            mp = C.find_mask(masks, t)
            if mp is None:
                continue
            img = C.imread(p); m = C.load_mask(mp, img.shape); ci, cm = C.crop_to_mask(img, m)
            rows.append(dict(data=lab, focus_m=focus, source=src, t=t, dist_m=d / 100, sigma=round(float(C.sigma_eq5(C.laplacian_cov(ci, cm), W)), 5), path=p))
        print(lab, focus, src, len(rows), flush=True)
    with open(os.path.join(ROOT, 'results', 'focus_sigma.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    mean = lambda lab, f: sorted({(r['dist_m'], ) for r in rows if r['data'] == lab and r['focus_m'] == f})
    def curve(lab, f, src=None):
        ds = sorted({r['dist_m'] for r in rows if r['data'] == lab and r['focus_m'] == f and (src is None or r['source'] == src)})
        return np.array(ds), np.array([np.mean([r['sigma'] for r in rows if r['data'] == lab and r['focus_m'] == f and r['dist_m'] == d
                                                and (src is None or r['source'] == src)]) for d in ds])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2))
    for f, col, mk in ((7, '#5B7DB1', 's'), (10, '#C98A2B', '^'), (15, RED, 'o')):
        x, y = curve('A', f); a1.plot(x, y, '-' + mk, color=col, lw=2.4 if f == 15 else 1.6, ms=5, label=f'對焦 {f} m')
    a1.set_title('既有資料（1.0–7.2 m，白色消防車，手繪遮罩）'); a1.set_xlabel('真實距離 (m)'); a1.set_ylabel('清晰度 σ（遮罩內）'); a1.grid(alpha=.3); a1.legend()
    peaks = {}
    for f, col, mk in ((7, '#5B7DB1', 's'), (15, RED, 'o')):
        x, y = curve('B', f); a2.plot(x, y, '-' + mk, color=col, lw=2.6 if f == 15 else 2.0, ms=6, label=f'對焦 {f} m' + ('（論文設定）' if f == 15 else ''))
        peaks[f] = dict(dist=[float(v) for v in x], sigma=[round(float(v), 4) for v in y], argmax_m=float(x[np.argmax(y)]))
    a2.axvline(7, color='#5B7DB1', ls=':', lw=1.2); a2.text(7.1, a2.get_ylim()[1] * 0.95 if a2.get_ylim()[1] else 1, '對焦平面 7 m', color='#5B7DB1', fontsize=10, va='top')
    a2.axvspan(1, 7, color='#eeeeee', zorder=0); a2.text(1.1, 0.02, '本研究驗證範圍 1–7 m', transform=a2.get_xaxis_transform(), fontsize=10, color='#555')
    a2.set_title('新渲染（1–13 m，白色消防車，CARLA 精確遮罩）'); a2.set_xlabel('真實距離 (m)'); a2.grid(alpha=.3); a2.legend(); a2.set_xticks(range(1, 14))
    fig.text(0.01, -0.03, 'CA-DFDS（本研究）清晰度 σ = CIECAM02 加權拉普拉斯遮罩內標準差，f/1.4 單張，每距離取平均。對焦 7 m 時清晰度在對焦平面附近達到高峰後下降'
             '（前後兩側同一個 σ 對應兩個距離＝散焦歧義）；對焦 15 m 時在 1–13 m 內單調。', fontsize=10, color='#555')
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'fig_16_sigma_vs_dist_focus.png'), dpi=300, bbox_inches='tight', facecolor='white'); plt.close(fig)
    # ambiguity pair: focus 7 m, find two distances on opposite sides of the peak with the closest σ
    x, y = np.array(peaks[7]['dist']), np.array(peaks[7]['sigma']); pk = peaks[7]['argmax_m']
    best = min(((abs(y[i] - y[j]), x[i], x[j], y[i], y[j]) for i in range(len(x)) for j in range(len(x)) if x[i] < pk < x[j]), default=None)
    pair = None
    if best:
        _, d1, d2, s1, s2 = best
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, d, s in zip(axes, (d1, d2), (s1, s2)):
            r = next(rr for rr in rows if rr['data'] == 'B' and rr['focus_m'] == 7 and rr['dist_m'] == d and rr['path'].endswith('shot01.png'))
            img = C.imread(r['path']); m = C.load_mask(C.find_mask([SETS[5][4][0]], r['t']), img.shape)
            ys, xs_ = np.nonzero(m); pad = 30
            crop = img[max(ys.min() - pad, 0):ys.max() + pad, max(xs_.min() - pad, 0):xs_.max() + pad]
            ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f'真實 {d:.0f} m　σ = {s:.2f}', fontsize=14)
        fig.suptitle(f'對焦 7 m：{d1:.0f} m 與 {d2:.0f} m 的清晰度幾乎相同（散焦歧義）', fontsize=15, color=RED)
        fig.text(0.01, 0.0, '新渲染白色消防車 f/1.4，裁切至車輛範圍（兩張影像車輛大小不同，但清晰度相近）。對焦 15 m（論文設定）時 1–13 m 不會出現這種情形。', fontsize=10, color='#555')
        fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'fig_16_ambiguity_pair.png'), dpi=300, bbox_inches='tight', facecolor='white'); plt.close(fig)
        pair = dict(near_m=d1, far_m=d2, sigma_near=s1, sigma_far=s2)
    mono15 = bool(np.all(np.diff(peaks[15]['sigma']) > 0))
    json.dump(dict(new_render=peaks, ambiguity_pair_focus7=pair, focus15_monotonic_1_13m=mono15),
              open(os.path.join(ROOT, 'results', 'focus_sigma_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(dict(peaks={k: (v['argmax_m'], v['sigma']) for k, v in peaks.items()}, pair=pair, mono15=mono15), ensure_ascii=False))


if __name__ == '__main__':
    main()
