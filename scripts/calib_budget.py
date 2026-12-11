# -*- coding: utf-8 -*-
"""Calibration cost curve (issue #1): how few calibration images still give a usable curve?

Uses the existing features only (features/cal_{white,gray,black}.npz, features/test_{red,green,blue,black}.npz).
Protocol = scripts/build_calibrations.py: per calibration distance average σ over the chosen shots, then fit a quadratic
d_cm = c2σ² + c1σ + c0 over the (colour, distance) points. Test = 480 images (4 colours × T01–T12 × 10), RMSE per image.
Grid:
  distances  13 (1.0–7.0 m every 0.5) | 7 (every 1 m) | 5 (1.0/2.5/4.0/5.5/7.0) | 4 (1/3/5/7) | 3 (1.0/4.0/7.0)
  shots/dist 10 | 5 | 3 | 1   (random subsets, 20 repeats with fixed seeds; 10 shots = all, 1 run)
  colours    white+gray+black | white | gray
  weights    paper (0.8136, 0.1782, 0.0081) | J only (1, 0, 0)
Output: results/calib_budget.csv, results/calib_budget.png (300 dpi), results/calib_budget_summary.json
Usage: python scripts/calib_budget.py
"""
import os, sys, csv, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cadfds_core as C

WEIGHTS = {'paper': C.W_OPT, 'jonly': (1.0, 0.0, 0.0)}
DSETS = {13: [100 + 50 * i for i in range(13)], 7: [100, 200, 300, 400, 500, 600, 700], 5: [100, 250, 400, 550, 700],
         4: [100, 300, 500, 700], 3: [100, 400, 700]}
SHOTS = [10, 5, 3, 1]
COLORS = {'white+gray+black': ['white', 'gray', 'black'], 'white': ['white'], 'gray': ['gray']}
REPEATS = 20


def load(name):
    z = np.load(os.path.join(ROOT, 'features', f'{name}.npz'), allow_pickle=True)
    return dict(cov=z['cov'], dist=z['dist_cm'].astype(float), t=z['t'])


def main():
    cal = {c: load(f'cal_{c}') for c in ('white', 'gray', 'black')}
    tests = [load(f'test_{c}') for c in ('red', 'green', 'blue', 'black')]
    sig = {w: {c: C.sigma_eq5(cal[c]['cov'], W) for c in cal} for w, W in WEIGHTS.items()}
    test = {w: (np.concatenate([C.sigma_eq5(T['cov'][T['t'] <= 12], W) for T in tests]),
                np.concatenate([T['dist'][T['t'] <= 12] for T in tests]) / 100) for w, W in WEIGHTS.items()}
    assert len(test['paper'][0]) == 480
    rows = []
    for w in WEIGHTS:
        xs, gt = test[w]
        for cname, cols in COLORS.items():
            for nd, dl in DSETS.items():
                for ns in SHOTS:
                    reps = 1 if ns == 10 else REPEATS
                    r = []
                    for k in range(reps):
                        rng = np.random.default_rng(1000 * nd + 10 * ns + k)
                        X, Y = [], []
                        for c in cols:
                            for d in dl:
                                idx = np.nonzero(cal[c]['dist'] == d)[0]
                                pick = idx if ns >= len(idx) else rng.choice(idx, ns, replace=False)
                                X.append(sig[w][c][pick].mean()); Y.append(d)
                        co = np.polyfit(X, Y, 2)
                        r.append(float(np.sqrt(((np.polyval(co, xs) / 100 - gt) ** 2).mean())))
                    rows.append(dict(weights=w, colors=cname, n_colors=len(cols), n_distances=nd, shots_per_distance=ns,
                                     total_images=len(cols) * nd * ns, repeats=reps, rmse_mean_m=round(float(np.mean(r)), 4),
                                     rmse_std_m=round(float(np.std(r)), 4), rmse_max_m=round(float(np.max(r)), 4)))
    out = os.path.join(ROOT, 'results', 'calib_budget.csv')
    with open(out, 'w', newline='', encoding='utf-8-sig') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    full = next(r for r in rows if r['weights'] == 'paper' and r['colors'] == 'white+gray+black' and r['n_distances'] == 13 and r['shots_per_distance'] == 10)
    # smallest budget within +5% / +10% of the full-set RMSE (paper weights, mean + worst case over repeats)
    summ = {'full_set': full}
    for tol in (0.05, 0.10):
        ok = [r for r in rows if r['weights'] == 'paper' and r['rmse_mean_m'] <= full['rmse_mean_m'] * (1 + tol)]
        best = min(ok, key=lambda r: (r['total_images'], r['rmse_mean_m']))
        summ[f'smallest_within_{int(tol * 100)}pct'] = best
    json.dump(summ, open(os.path.join(ROOT, 'results', 'calib_budget_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial']; plt.rcParams['font.size'] = 12
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (cname, cols) in zip(axes, COLORS.items()):
        for w, col, lab in (('paper', '#B03A2E', 'CA-DFDS（論文權重）'), ('jonly', '#5B7DB1', '只用 J')):
            for ns, mk in zip(SHOTS, 'osD^'):
                rr = sorted([r for r in rows if r['weights'] == w and r['colors'] == cname and r['shots_per_distance'] == ns], key=lambda r: r['total_images'])
                x = [r['total_images'] for r in rr]; y = np.array([r['rmse_mean_m'] for r in rr]); s = np.array([r['rmse_std_m'] for r in rr])
                ax.plot(x, y, marker=mk, color=col, alpha=1 if w == 'paper' else .55, lw=1.6, ms=5,
                        label=f'{lab}，每距離 {ns} 張' if cname == 'white+gray+black' else None)
                ax.fill_between(x, y - s, y + s, color=col, alpha=.12)
        ax.axhline(full['rmse_mean_m'], color='#444', ls='--', lw=1)
        ax.set_xscale('log'); ax.set_title(f'校正車色：{cname}'); ax.set_xlabel('校正影像總張數（對數軸）'); ax.grid(alpha=.3)
    axes[0].set_ylabel('測試集 RMSE (m)'); axes[0].set_ylim(0.25, 0.8)
    fig.legend(loc='lower center', ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.01, -0.12, f'測試：CARLA 紅綠藍黑 × 1.2–6.7 m × 10 張 = 480 張；距離數 13/7/5/4/3；子取樣 20 次（固定 seed），帶 = ±1 標準差；虛線 = 全部 390 張（{full["rmse_mean_m"]:.3f} m）',
             fontsize=10, color='#555')
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'calib_budget.png'), dpi=300, bbox_inches='tight', facecolor='white')
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
