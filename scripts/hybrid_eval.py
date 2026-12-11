# -*- coding: utf-8 -*-
"""Near/far hybrid of CA-DFDS (near) and UniDepthV2 (far) — issue #2. No models are re-run.

Per-image inputs (matched by image path):
  CA-DFDS     features/{cal,test}_<color>.npz → paper weights → curve `opt`              (hand masks)
  UniDepthV2  results/deep_calib.csv (calibration set), results/deep_baselines.csv (test) → linear curve `unidepth_lin`
  rotation    results/demo/rotation_deep.csv (UniDepthV2 on the 180°-rotated test images); CA-DFDS is rotation-invariant
              (RESULTS supplement S: max change 0.000 m), so its rotated estimate = original estimate.
Strategies — every threshold / weight is chosen by minimising RMSE on the CALIBRATION set (white+gray+black, 1.0–7.0 m,
390 images); the test set (480 images) is only used for reporting:
  A  hard switch on the CA-DFDS estimate: d = CA if CA < T else Uni
  B  linear blend on the CA-DFDS estimate: w = clip((CA − d0)/(d1 − d0), 0, 1), d = (1 − w)·CA + w·Uni
  C  hard switch on the sharpness σ: d = CA if σ < S else Uni
  (oracle: switch on the TRUE distance at 3.7 m — reference only, not deployable)
Output: results/hybrid.csv (per test image), results/hybrid_summary.json, results/hybrid.png
Usage: python scripts/hybrid_eval.py
"""
import os, sys, csv, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cadfds_core as C

CAL = json.load(open(os.path.join(ROOT, 'results', 'calibration_methods.json'), encoding='utf-8'))
key = lambda p: os.path.normcase(os.path.abspath(str(p))).replace('\\', '/').lower()
lin = lambda x: np.polyval(CAL['unidepth_lin']['coef_cm'], x) / 100
opt = lambda s: np.polyval(CAL['opt']['coef_cm'], s) / 100
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))


def csv_by_path(name, col):
    return {key(r['path']): float(r[col]) for r in csv.DictReader(open(os.path.join(ROOT, 'results', *name.split('/')), encoding='utf-8-sig'))}


def collect(kind, colors, uni, rot=None):
    out = dict(color=[], t=[], gt=[], sigma=[], ca=[], uni=[], uni_rot=[], path=[])
    for c in colors:
        z = np.load(os.path.join(ROOT, 'features', f'{kind}_{c}.npz'), allow_pickle=True)
        for i, p in enumerate(z['path']):
            if kind == 'test' and z['t'][i] > 12:
                continue
            k = key(p)
            if k not in uni:
                raise KeyError(f'no UniDepth value for {p}')
            s = C.sigma_eq5(z['cov'][i], CAL['opt']['weights'])
            out['color'].append(c); out['t'].append(int(z['t'][i])); out['gt'].append(z['dist_cm'][i] / 100)
            out['sigma'].append(s); out['ca'].append(opt(s)); out['uni'].append(lin(uni[k])); out['path'].append(str(p))
            out['uni_rot'].append(lin(rot[k]) if rot else np.nan)
    return {k: np.array(v) if k not in ('color', 'path') else v for k, v in out.items()}


def A(D, T):
    return np.where(D['ca'] < T, D['ca'], D['uni'])


def B(D, d0, d1, uni='uni'):
    w = np.clip((D['ca'] - d0) / (d1 - d0), 0, 1)
    return (1 - w) * D['ca'] + w * D[uni]


def Cs(D, S, uni='uni'):
    return np.where(D['sigma'] < S, D['ca'], D[uni])


def main():
    cal = collect('cal', ['white', 'gray', 'black'], csv_by_path('deep_calib.csv', 'unidepth_m'))
    te = collect('test', ['red', 'green', 'blue', 'black'], csv_by_path('deep_baselines.csv', 'unidepth_m'),
                 csv_by_path('demo/rotation_deep.csv', 'unidepth_rot_m'))
    assert len(cal['gt']) == 390 and len(te['gt']) == 480
    # --- choose parameters on the calibration set only
    Ts = np.arange(1.0, 7.51, 0.05)
    T = float(Ts[np.argmin([rmse(A(cal, t) - cal['gt']) for t in Ts])])
    grid = [(a, b) for a in np.arange(1.0, 7.01, 0.1) for b in np.arange(1.2, 8.01, 0.1) if b > a + 0.05]
    d0, d1 = grid[int(np.argmin([rmse(B(cal, a, b) - cal['gt']) for a, b in grid]))]
    Ss = np.unique(np.round(np.quantile(cal['sigma'], np.linspace(0, 1, 400)), 4))
    S = float(Ss[np.argmin([rmse(Cs(cal, s) - cal['gt']) for s in Ss])])
    params = dict(A_threshold_m=round(T, 2), B_d0_m=round(float(d0), 2), B_d1_m=round(float(d1), 2), C_sigma_threshold=round(S, 4),
                  C_equivalent_distance_m=round(float(opt(S)), 3))
    # --- predictions on the test set (original and rotated 180°)
    rot = dict(te, uni=te['uni_rot'])
    P = {'cadfds': (te['ca'], te['ca']), 'unidepth_lin': (te['uni'], te['uni_rot']),
         'A_switch': (A(te, T), A(rot, T)), 'B_blend': (B(te, d0, d1), B(rot, d0, d1)), 'C_sigma': (Cs(te, S), Cs(rot, S)),
         'oracle_gt3.7': (np.where(te['gt'] <= 3.7, te['ca'], te['uni']), np.where(te['gt'] <= 3.7, te['ca'], te['uni_rot']))}
    near, far = te['gt'] <= 3.7, te['gt'] > 3.7
    calres = {'cadfds': cal['ca'], 'unidepth_lin': cal['uni'], 'A_switch': A(cal, T), 'B_blend': B(cal, d0, d1), 'C_sigma': Cs(cal, S)}
    summ = {}
    for k, (p, pr) in P.items():
        e, er = p - te['gt'], pr - te['gt']
        summ[k] = dict(rmse_m=round(rmse(e), 4), rmse_near_le3_7_m=round(rmse(e[near]), 4), rmse_far_gt3_7_m=round(rmse(e[far]), 4),
                       rmse_rot180_m=round(rmse(er), 4), bias_m=round(float(e.mean()), 4),
                       calib_set_rmse_m=round(rmse(calres[k] - cal['gt']), 4) if k in calres else None,
                       by_color={c: round(rmse(e[np.array(te['color']) == c]), 4) for c in ('red', 'green', 'blue', 'black')})
    tim = json.load(open(os.path.join(ROOT, 'results', 'timing_full_pipeline.json'), encoding='utf-8'))
    ca_ms = tim['gpu']['gpu_fp32_full']['total']['median_ms']
    uni_ms = float(np.median([float(r['unidepth_ms']) for r in csv.DictReader(open(os.path.join(ROOT, 'results', 'deep_baselines.csv'), encoding='utf-8-sig'))]))
    timing = dict(cadfds_gpu_fp32_full_ms=ca_ms, unidepth_inference_ms=round(uni_ms, 1),
                  hybrid_sequential_ms=round(ca_ms + uni_ms, 1) if ca_ms else None,
                  note='CA-DFDS = full pipeline incl. image read (results/timing_full_pipeline.json, gpu_fp32_full); UniDepthV2 = model inference '
                       'only (deep_baselines.csv unidepth_ms median, image already in memory). Hybrid = both run on every frame, sequentially; '
                       'strategy A/C could skip UniDepthV2 for near frames, which is not timed here.')
    json.dump(dict(params=params, results=summ, timing=timing, n_test=480, n_calib=390,
                   note='Parameters chosen on the calibration set only; oracle uses the true distance and is not deployable.'),
              open(os.path.join(ROOT, 'results', 'hybrid_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    with open(os.path.join(ROOT, 'results', 'hybrid.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['color', 't', 'gt_m', 'sigma', 'cadfds_m', 'unidepth_lin_m', 'unidepth_lin_rot_m', 'A_switch_m', 'B_blend_m', 'C_sigma_m',
                    'A_switch_rot_m', 'B_blend_rot_m', 'C_sigma_rot_m', 'path'])
        for i in range(480):
            w.writerow([te['color'][i], te['t'][i], te['gt'][i], round(te['sigma'][i], 5)] +
                       [round(float(x), 4) for x in (te['ca'][i], te['uni'][i], te['uni_rot'][i], P['A_switch'][0][i], P['B_blend'][0][i],
                                                     P['C_sigma'][0][i], P['A_switch'][1][i], P['B_blend'][1][i], P['C_sigma'][1][i])] + [te['path'][i]])
    # --- figure
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial']; plt.rcParams['font.size'] = 12
    names = [('cadfds', 'CA-DFDS'), ('unidepth_lin', 'UniDepthV2'), ('A_switch', '混合 A\n切換'),
             ('B_blend', '混合 B\n加權'), ('C_sigma', '混合 C\nσ 切換')]
    cols = ['#B03A2E', '#5B7DB1', '#7A9A65', '#7A9A65', '#7A9A65']
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.0), sharey=False)
    for ax, (m, ttl) in zip(axes, [('rmse_m', '整體（480 張）'), ('rmse_near_le3_7_m', '近距離 ≤ 3.7 m'), ('rmse_far_gt3_7_m', '遠距離 > 3.7 m'), ('rmse_rot180_m', '影像旋轉 180°')]):
        v = [summ[k][m] for k, _ in names]
        b = ax.bar(range(len(v)), v, color=cols)
        for r, x in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, x, f'{x:.3f}', ha='center', va='bottom', fontsize=11)
        ax.set_xticks(range(len(v))); ax.set_xticklabels([n for _, n in names], fontsize=10); ax.set_title(ttl)
        ax.set_ylim(0, max(v) * 1.18); ax.grid(axis='y', alpha=.3)
    axes[0].set_ylabel('RMSE (m)')
    fig.text(0.01, -0.02, f'混合 A：CA-DFDS 估測 < {T:.2f} m 用 CA-DFDS，否則 UniDepthV2；B：在 {d0:.1f}–{d1:.1f} m 之間線性加權；C：σ < {S:.2f}（約 {float(opt(S)):.2f} m）時用 CA-DFDS。UniDepthV2 皆為線性校正。', fontsize=10, color='#555')
    fig.text(0.01, -0.07, 'CARLA 測試集紅綠藍黑 × 1.2–6.7 m × 10 張（手繪遮罩）；混合參數只用校正集（白／灰／黑 1.0–7.0 m，390 張）決定；UniDepthV2 旋轉後沿用原線性校正',
             fontsize=10, color='#555')
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'hybrid.png'), dpi=300, bbox_inches='tight', facecolor='white')
    print(json.dumps(dict(params=params, timing=timing), ensure_ascii=False))
    for k, v in summ.items():
        print(f"{k:14s} all {v['rmse_m']:.3f} near {v['rmse_near_le3_7_m']:.3f} far {v['rmse_far_gt3_7_m']:.3f} rot {v['rmse_rot180_m']:.3f} cal {v['calib_set_rmse_m']}")


if __name__ == '__main__':
    main()
