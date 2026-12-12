# -*- coding: utf-8 -*-
"""Grayscale vs CIECAM02 figures for the slides (issue #14). Uses existing features + curves; no new experiment.

Estimates: features/test_<color>.npz → paper weights / J only / grayscale σ → curves in results/calibration_methods.json
(the same numbers as results/method_comparison_per_image.csv, hand masks; 480 images).
  fig_14_gray_vs_ciecam.png      3 images where CA-DFDS improves most over grayscale (blue/black, distinct colour+distance)
                                 + 1 where grayscale is better (red/green); input | |gray Laplacian| | |CIECAM02-weighted Laplacian|
  fig_14_err_vs_dist_{blue,black}.png   per-distance RMSE (10 shots) — grayscale vs CA-DFDS vs J only
  fig_14_edge_profile.png        one horizontal line across the rear stripes: R, G, B, gray, J values and their |Laplacian|
Usage: .venv-cadfds/Scripts/python.exe scripts/fig_gray_vs_ciecam.py
"""
import os, sys, json
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cadfds_core as C
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
MASK = os.path.join(DATA, 'firetruck_black', 'Test_dataset_Focus1500cm_f1.4_f22.0_mask')
CAL = json.load(open(os.path.join(ROOT, 'results', 'calibration_methods.json'), encoding='utf-8'))
P = lambda k, x: np.polyval(CAL[k]['coef_cm'], x) / 100
RED, GRAY, BLUE = '#B03A2E', '#7F7F7F', '#5B7DB1'
ZH = {'red': '紅色', 'green': '綠色', 'blue': '藍色', 'black': '黑色'}
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial']; plt.rcParams['font.size'] = 12
OUT = lambda n: os.path.join(ROOT, 'results', n)


def rows():
    R = []
    for c in ('red', 'green', 'blue', 'black'):
        z = np.load(os.path.join(ROOT, 'features', f'test_{c}.npz'), allow_pickle=True)
        for i in range(len(z['t'])):
            if z['t'][i] > 12:
                continue
            gt = z['dist_cm'][i] / 100
            R.append(dict(color=c, t=int(z['t'][i]), gt=gt, path=str(z['path'][i]),
                          ca=float(P('opt', C.sigma_eq5(z['cov'][i], CAL['opt']['weights']))),
                          j=float(P('jonly', C.sigma_eq5(z['cov'][i], CAL['jonly']['weights']))), gray=float(P('gray', z['gray'][i]))))
    for r in R:
        r['gain'] = abs(r['gray'] - r['gt']) - abs(r['ca'] - r['gt'])
    return R


def pick(R, colors, best, n):
    out, seen = [], set()
    for r in sorted([r for r in R if r['color'] in colors], key=lambda r: -r['gain'] if best else r['gain']):
        if (r['color'], r['t']) not in seen and r['t'] not in {x['t'] for x in out}:
            out.append(r); seen.add((r['color'], r['t']))
        if len(out) == n:
            break
    return out


def maps(r):
    img = C.imread(r['path']); m = C.load_mask(C.find_mask([MASK], r['t']), img.shape)
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    g = np.abs(cv2.Laplacian(cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY).astype(np.float64), cv2.CV_64F, ksize=3))
    L = [cv2.Laplacian(x, cv2.CV_64F, ksize=3) for x in C.ciecam_channels(img)]
    w = CAL['opt']['weights']; cc = np.abs(w[0] * L[0] + w[1] * L[1] + w[2] * L[2])
    ys, xs = np.nonzero(m); pad = 20
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    crop = lambda a: a[y0:y1, x0:x1]
    return cv2.cvtColor(crop(img), cv2.COLOR_BGR2RGB), crop(g), crop(cc), crop(m)


def heat(a, m, vmax):
    v = np.clip(a / vmax, 0, 1) ** 0.5
    rgb = (plt.cm.inferno(v)[..., :3] * 255).astype(np.uint8); rgb[~m] = 235
    return rgb


def fig_pairs(R):
    sel = [(r, True) for r in pick(R, ('blue', 'black'), True, 3)] + [(r, False) for r in pick(R, ('red', 'green'), False, 1)]
    fig, axes = plt.subplots(len(sel), 3, figsize=(13.5, 3.6 * len(sel)))
    for k, (r, good) in enumerate(sel):
        img, g, cc, m = maps(r)
        # each map scaled by its own 99th percentile inside the mask (the two quantities have different units)
        for j, (a, ttl) in enumerate([(img, '輸入影像（f/1.4）'), (heat(g, m, np.percentile(g[m], 99)), '灰階拉普拉斯（|Lap(Y)|）'),
                                      (heat(cc, m, np.percentile(cc[m], 99)), 'CIECAM02 加權拉普拉斯（本研究）')]):
            ax = axes[k, j]; ax.imshow(a); ax.set_xticks([]); ax.set_yticks([])
            if k == 0:
                ax.set_title(ttl, fontsize=13, color=RED if j == 2 else '#222')
        eg, ec = r['gray'] - r['gt'], r['ca'] - r['gt']
        axes[k, 0].set_ylabel(f"{ZH[r['color']]}車　真實 {r['gt']:.1f} m" + ('' if good else '\n（灰階較好的例子）'), fontsize=12)
        axes[k, 1].set_xlabel(f'灰階估測 {r["gray"]:.2f} m　誤差 {eg:+.2f} m', fontsize=12, color='#333')
        axes[k, 2].set_xlabel(f'CA-DFDS（本研究）{r["ca"]:.2f} m　誤差 {ec:+.2f} m', fontsize=12, color=RED, fontweight='bold')
    fig.text(0.01, 0.0, '前 3 列：480 張中 CA-DFDS 相對灰階改善最多的藍／黑色車（不同距離）；最後一列：灰階改善最多的紅／綠色車（如實呈現）。\n'
             '清晰度圖各自以遮罩內第 99 百分位正規化（單位不同）；估測值與 results/method_comparison_per_image.csv 相同（手繪遮罩、白／灰／黑校正）。',
             fontsize=10, color='#555')
    fig.tight_layout(rect=(0, 0.035, 1, 1)); fig.savefig(OUT('fig_14_gray_vs_ciecam.png'), dpi=300, facecolor='white'); plt.close(fig)
    return sel


def fig_err(R, color):
    ts = sorted({r['t'] for r in R})
    d = [next(r['gt'] for r in R if r['t'] == t) for t in ts]
    rm = lambda k: [float(np.sqrt(np.mean([(r[k] - r['gt']) ** 2 for r in R if r['color'] == color and r['t'] == t]))) for t in ts]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(d, rm('gray'), '-s', color=GRAY, lw=2, label='灰階拉普拉斯（傳統 DFD）')
    ax.plot(d, rm('j'), '--^', color=BLUE, lw=1.6, label='只用 J（CIECAM02 明度）')
    ax.plot(d, rm('ca'), '-o', color=RED, lw=2.6, label='CA-DFDS（本研究）')
    tot = {k: float(np.sqrt(np.mean([(r[k] - r['gt']) ** 2 for r in R if r['color'] == color]))) for k in ('gray', 'j', 'ca')}
    ax.set_xlabel('真實距離 (m)'); ax.set_ylabel('RMSE (m)'); ax.grid(alpha=.3); ax.set_xticks(d); ax.set_xticklabels([f'{x:.1f}' for x in d], fontsize=10)
    ax.set_title(f'{ZH[color]}消防車：各距離誤差（每點 10 張）'); ax.legend(fontsize=10, loc='upper left')
    fig.text(0.01, -0.02, f'整體 RMSE：灰階 {tot["gray"]:.3f}、只用 J {tot["j"]:.3f}、CA-DFDS {tot["ca"]:.3f} m（120 張）；手繪遮罩、白／灰／黑校正',
             fontsize=10, color='#555')
    fig.tight_layout(); fig.savefig(OUT(f'fig_14_err_vs_dist_{color}.png'), dpi=300, bbox_inches='tight', facecolor='white'); plt.close(fig)
    return tot


def fig_profile(r):
    """Two horizontal lines on the same image: (1) across the yellow/black chevron (row with most yellow pixels inside the
    mask), (2) across a dark panel (row with the darkest mean inside the mask, away from the chevron). Edge strengths are
    normalised by each method's 99th percentile over the WHOLE mask, so the two lines are comparable within a method."""
    img = C.imread(r['path']); m = C.load_mask(C.find_mask([MASK], r['t']), img.shape)
    blur = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float64)
    B, Gc, Rc = blur[..., 0], blur[..., 1], blur[..., 2]
    Y = 0.299 * Rc + 0.587 * Gc + 0.114 * B
    ch = C.ciecam_channels(img); J = ch[0]
    w = CAL['opt']['weights']; L = [cv2.Laplacian(x, cv2.CV_64F, ksize=3) for x in ch]
    lg = np.abs(cv2.Laplacian(Y, cv2.CV_64F, ksize=3)); lc = np.abs(w[0] * L[0] + w[1] * L[1] + w[2] * L[2])
    ng, nc = np.percentile(lg[m], 99), np.percentile(lc[m], 99)
    yellow = ((Rc + Gc) / 2 - B > 40) & m
    ys, xs = np.nonzero(m)
    y_s = int(np.argmax(yellow.sum(1)))
    xr = np.nonzero(yellow[y_s])[0]; xa, xb = int(xr.min()) - 20, int(xr.max()) + 20
    dark = np.array([Y[k][m[k]].mean() if m[k].sum() > 200 else np.inf for k in range(Y.shape[0])])   # mean gray per row inside the mask
    cand = [k for k in range(ys.min() + 10, ys.max() - 10) if abs(k - y_s) > 150 and 15 <= dark[k] <= 40]   # dark but not clipped to 0
    y_d = int(min(cand, key=lambda k: dark[k]))
    xd = np.nonzero(m[y_d])[0]; xc, xe = int(xd.min()) + 10, int(min(xd.min() + 10 + (xb - xa), xd.max()))
    stat = {}
    fig = plt.figure(figsize=(14, 9.6)); gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1, 1])
    a0 = fig.add_subplot(gs[0, :]); a0.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[ys.min():ys.max(), xs.min():xs.max()],
                                                extent=(xs.min(), xs.max(), ys.max(), ys.min()))
    a0.plot([xa, xb], [y_s, y_s], color='#00c8ff', lw=2.5); a0.plot([xc, xe], [y_d, y_d], color='#ff7f0e', lw=2.5)
    a0.text(xb + 15, y_s, '① 條紋', color='#00a0d0', fontsize=12, va='center'); a0.text(xe + 15, y_d, '② 暗部面板', color='#ff7f0e', fontsize=12, va='center')
    a0.set_xticks([]); a0.set_yticks([]); a0.set_title(f'{ZH[r["color"]]}車 {r["gt"]:.1f} m：兩條水平取樣線', fontsize=13)
    for col, (yy, x0, x1, ttl) in enumerate([(y_s, xa, xb, '① 黃／黑條紋'), (y_d, xc, xe, '② 暗部面板')]):
        xx = np.arange(x0, x1); a1 = fig.add_subplot(gs[1, col]); a2 = fig.add_subplot(gs[2, col])
        for a, c_, lab in [(Rc, '#d62728', 'R'), (Gc, '#2ca02c', 'G'), (B, '#1f77b4', 'B'), (Y, GRAY, '灰階 Y')]:
            a1.plot(xx, a[yy, x0:x1], color=c_, lw=2.2 if lab == '灰階 Y' else 1.2, label=lab)
        a1.plot(xx, J[yy, x0:x1] * 2.55, color=RED, lw=2, ls='--', label='J ×2.55')
        a1.set_title(ttl + '：像素值', fontsize=12); a1.grid(alpha=.3)
        if col == 0:
            a1.legend(ncol=5, fontsize=9, loc='upper right')
        g_, c2 = lg[yy, x0:x1] / ng, lc[yy, x0:x1] / nc
        a2.plot(xx, g_, color=GRAY, lw=1.6, label='灰階 |Lap(Y)|'); a2.plot(xx, c2, color=RED, lw=1.6, label='CIECAM02 加權（本研究）')
        a2.set_title(ttl + '：邊緣強度（÷ 遮罩內 99 百分位）', fontsize=12); a2.grid(alpha=.3); a2.set_xlabel('x（像素）')
        if col == 0:
            a2.legend(fontsize=9)
        stat['stripe' if col == 0 else 'dark'] = dict(row=yy, x=[x0, x1], gray_mean=round(float(g_.mean()), 4), ciecam_mean=round(float(c2.mean()), 4),
                                                     Y_mean=round(float(Y[yy, x0:x1].mean()), 2))
    rg = stat['dark']['gray_mean'] / stat['stripe']['gray_mean']; rc = stat['dark']['ciecam_mean'] / stat['stripe']['ciecam_mean']
    stat['dark_to_stripe_ratio'] = dict(gray=round(rg, 3), ciecam=round(rc, 3))
    fig.text(0.01, -0.01, f'① 條紋邊緣兩者都有明顯反應。② 暗部（平均灰階 {stat["dark"]["Y_mean"]:.0f}／255）只有幾個灰階值的細小變化：灰階拉普拉斯幾乎沒有反應，'
             f'CIECAM02 加權因 J 在暗部的非線性曲線放大了這些差異而有明顯反應。\n'
             f'暗部相對條紋的平均反應：灰階 {rg:.2f} 倍、CIECAM02 {rc:.2f} 倍。黑色車大部分是暗部，這是 CA-DFDS 在黑色車上較灰階準的一個可見線索（單張示意，非統計證明）。',
             fontsize=10, color='#555')
    fig.tight_layout(); fig.savefig(OUT('fig_14_edge_profile.png'), dpi=300, bbox_inches='tight', facecolor='white'); plt.close(fig)
    return stat


def main():
    R = rows(); assert len(R) == 480
    sel = fig_pairs(R)
    tot = {c: fig_err(R, c) for c in ('blue', 'black')}
    prof = fig_profile(sel[0][0])
    json.dump(dict(selected=[dict(color=r['color'], t=r['t'], gt_m=r['gt'], gray_m=round(r['gray'], 4), cadfds_m=round(r['ca'], 4),
                                  improvement_m=round(r['gain'], 4), path=r['path'], role='CA-DFDS better' if g else 'grayscale better') for r, g in sel],
                   rmse_by_color=tot, profile=prof),
              open(OUT('fig_14_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(dict(sel=[(r['color'], r['t'], round(r['gain'], 3)) for r, _ in sel], tot=tot), ensure_ascii=False))


if __name__ == '__main__':
    main()
