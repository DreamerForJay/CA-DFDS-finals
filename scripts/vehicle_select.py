# -*- coding: utf-8 -*-
"""Vehicle-specific calibration-curve selection (issue #4), leave-one-vehicle-out (LOVO).

Data: features/{cal,test}_<c>.npz (fire truck) + features/texture_f22_firetruck_*.npz, features/mv_*_{calib,test}.npz
(RESULTS supplement R, exact CARLA masks), results/vehicle_yolo_classes.csv (scripts/vehicle_select_prep.py).
Feature σ = CA-DFDS paper weights. Curves: per (vehicle, colour, distance) mean, quadratic d = f(x) (same as m7 / build_calibrations).
For each held-out vehicle V (pool = the calibrated vehicles ≠ V; truck_carlacola has no calibration set → pool = all 4):
  A   fire-truck curve (paper setting)                          [supplement R A]
  D   one curve pooled over the pool                             [supplement R D]
  B   V's own curve (oracle reference, not available for an unseen vehicle)   [supplement R B]
  S1  YOLO class of the image → pooled curve of pool vehicles whose majority YOLO class is the same; no detection / no
      vehicle of that class in the pool → D
  S2  texture matching: for every pool vehicle u, d_u = f_u(σ); pick the u whose f/22 texture-vs-distance curve g_u(d_u)
      is closest to the image's f/22 texture (|log ratio|) → d_u
  S3  one pooled curve on x = σ / texture_f22 (texture normalisation)
S2/S3 need the f/22 image as well (second exposure, like STMAP); S1 needs YOLO.
Second mode 'library' (prefix lib_): every calibrated type is in the curve library (pool = all 4); S1/S2/S3 then select among
curves that include the vehicle's own — the deployment case where the vehicle type was calibrated beforehand.
Output: results/vehicle_select.csv (strategy × held-out vehicle × colour), results/vehicle_select_summary.json
Usage: python scripts/vehicle_select.py
"""
import os, sys, csv, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cadfds_core as C

W = np.array(C.W_OPT)
F = lambda *p: os.path.join(ROOT, 'features', *p)
CALV = ['firetruck', 'sedan_charger', 'suv_patrol', 'truck_ambulance']
TESTV = CALV + ['truck_carlacola']


def load(path, tex=None):
    z = np.load(path, allow_pickle=True)
    t = tex if tex is not None else z['texture_f22']
    sig = C.sigma_eq5(z['cov'], W)
    ok = np.isfinite(sig) & np.isfinite(t) & np.isfinite(z['dist_cm'])
    return dict(sigma=sig[ok], tex=np.asarray(t, float)[ok], d=z['dist_cm'][ok] / 100, path=np.array([str(p) for p in z['path']])[ok])


def data():
    cal, test = {}, {}
    tc, tt = np.load(F('texture_f22_firetruck_cal.npz')), np.load(F('texture_f22_firetruck_test.npz'))
    cal['firetruck'] = {c: load(F(f'cal_{c}.npz'), tc[c]) for c in ('white', 'gray', 'black')}
    test['firetruck'] = {c: load(F(f'test_{c}.npz'), tt[c]) for c in ('red', 'green', 'blue', 'black')}
    for v in CALV[1:]:
        cal[v] = {c: load(F(f'mv_{v}_{c}_calib.npz')) for c in ('white', 'gray', 'black')}
        test[v] = {c: load(F(f'mv_{v}_{c}_test.npz')) for c in ('red', 'blue', 'black')}
    test['truck_carlacola'] = {'native': load(F('mv_truck_carlacola_native_test.npz'))}
    return cal, test


def fit(sets, key):
    X, Y = [], []
    for D in sets:
        for d in np.unique(D['d']):
            X.append(np.mean(D[key][D['d'] == d]) if key != 'ratio' else np.mean((D['sigma'] / D['tex'])[D['d'] == d])); Y.append(d)
    return np.polyfit(X, Y, 2)


def tex_curve(sets):
    X, Y = [], []
    for D in sets:
        for d in np.unique(D['d']):
            X.append(d); Y.append(np.mean(D['tex'][D['d'] == d]))
    return np.polyfit(X, Y, 2)


def main():
    cal, test = data()
    yolo = {}
    for r in csv.DictReader(open(os.path.join(ROOT, 'results', 'vehicle_yolo_classes.csv'), encoding='utf-8-sig')):
        yolo[os.path.normcase(r['path'])] = r['yolo_cls']
    major = {}
    for v in TESTV:
        cls = [yolo[os.path.normcase(p)] for D in test[v].values() for p in D['path'] if yolo.get(os.path.normcase(p), 'none') != 'none']
        major[v] = max(set(cls), key=cls.count)
    rows, per = [], {}
    for mode, V in [('LOVO', v) for v in TESTV] + [('library', v) for v in TESTV]:
        pool = [u for u in CALV if u != V] if mode == 'LOVO' else list(CALV)
        poolsets = sum((list(cal[u].values()) for u in pool), [])
        cA = fit(list(cal['firetruck'].values()), 'sigma'); cD = fit(poolsets, 'sigma')
        cB = fit(list(cal[V].values()), 'sigma') if V in cal else None
        fu = {u: fit(list(cal[u].values()), 'sigma') for u in pool}
        gu = {u: tex_curve(list(cal[u].values())) for u in pool}
        cls_curve = {c: fit(sum((list(cal[u].values()) for u in pool if major[u] == c), []), 'sigma') for c in {major[u] for u in pool}}
        cR = fit(poolsets, 'ratio')
        for col, D in test[V].items():
            s, tx, gt = D['sigma'], D['tex'], D['d']
            pred = {'A_firetruck': np.polyval(cA, s) / 100 * 100 / 100, 'D_pooled_LOVO': np.polyval(cD, s)}
            pred['A_firetruck'] = np.polyval(cA, s)
            if cB is not None:
                pred['B_own_oracle'] = np.polyval(cB, s)
            cls = np.array([yolo.get(os.path.normcase(p), 'none') for p in D['path']])
            pred['S1_yolo_class'] = np.array([np.polyval(cls_curve[c], x) if c in cls_curve else np.polyval(cD, x) for c, x in zip(cls, s)])
            cand = np.array([np.polyval(fu[u], s) for u in pool])                    # (n_pool, n)
            score = np.array([np.abs(np.log(tx / np.maximum(np.polyval(gu[u], cand[k]), 1e-6))) for k, u in enumerate(pool)])
            pick = np.argmin(score, 0)
            pred['S2_texture_match'] = cand[pick, np.arange(len(s))]
            pred['S3_sigma_over_texture'] = np.polyval(cR, s / tx)
            if mode == 'library':      # every calibrated type is in the library: A/B/D are the same as LOVO except D, skip duplicates
                pred = {f'lib_{k}': v for k, v in pred.items() if k in ('D_pooled_LOVO', 'S1_yolo_class', 'S2_texture_match', 'S3_sigma_over_texture')}
                pred = {k.replace('D_pooled_LOVO', 'D_pooled_all'): v for k, v in pred.items()}
            for k, p in pred.items():
                e = p - gt
                rows.append(dict(strategy=k, held_out=V, color=col, n=len(e), rmse_m=round(float(np.sqrt(np.mean(e ** 2))), 4), bias_m=round(float(e.mean()), 4)))
                per.setdefault((k, V), []).append(e)
            u_pick = [pool[i] for i in pick]
            per.setdefault(('S2_picks' if mode == 'LOVO' else 'lib_S2_picks', V), []).extend(u_pick)
    summ = {}
    for (k, V), E in per.items():
        if k.endswith('S2_picks'):
            continue
        e = np.concatenate(E); summ.setdefault(k, {})[V] = round(float(np.sqrt(np.mean(e ** 2))), 4)
        rows.append(dict(strategy=k, held_out=V, color='ALL', n=len(e), rmse_m=summ[k][V], bias_m=round(float(e.mean()), 4)))
    for k in summ:
        summ[k]['mean_over_vehicles'] = round(float(np.mean([summ[k][v] for v in TESTV if v in summ[k]])), 4)
    picks = {V: {u: per[('S2_picks', V)].count(u) for u in set(per[('S2_picks', V)])} for V in TESTV}
    lib_picks = {V: {u: per[('lib_S2_picks', V)].count(u) for u in set(per[('lib_S2_picks', V)])} for V in TESTV}
    lib_acc = {V: round(lib_picks[V].get(V, 0) / sum(lib_picks[V].values()), 3) for V in CALV}
    with open(os.path.join(ROOT, 'results', 'vehicle_select.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(rmse_all_colors=summ, yolo_majority_class=major, s2_texture_picks=picks, library_s2_texture_picks=lib_picks, library_s2_accuracy=lib_acc,
                   note='LOVO: held-out vehicle never used for calibration (except B = oracle reference). CA-DFDS paper weights. '
                        'firetruck test = 4 colours × T01–T12 (hand masks); other vehicles = exact CARLA masks, T01–T13.'),
              open(os.path.join(ROOT, 'results', 'vehicle_select_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('YOLO majority', major)
    hdr = ['A_firetruck', 'D_pooled_LOVO', 'S1_yolo_class', 'S2_texture_match', 'S3_sigma_over_texture', 'B_own_oracle']
    print('held-out'.ljust(18), ' '.join(h[:12].rjust(13) for h in hdr))
    for V in TESTV + ['mean_over_vehicles']:
        print(V.ljust(18), ' '.join(f"{summ[h].get(V, float('nan')):13.3f}" for h in hdr))
    print('S2 picks', picks)
    hdr2 = ['lib_D_pooled_all', 'lib_S1_yolo_class', 'lib_S2_texture_match', 'lib_S3_sigma_over_texture', 'B_own_oracle']
    print('LIBRARY'.ljust(18), ' '.join(h[4:16].rjust(13) for h in hdr2))
    for V in TESTV + ['mean_over_vehicles']:
        print(V.ljust(18), ' '.join(f"{summ[h].get(V, float('nan')):13.3f}" for h in hdr2))
    print('library S2 accuracy (own vehicle picked)', lib_acc)


if __name__ == '__main__':
    main()
