# -*- coding: utf-8 -*-
"""Per-frame evaluation of the continuous CARLA sequences (scripts/gen_continuous.py) for the demo (C-J1 / C-L1).

For every frame of <DATA>/continuous/<scenario>/ and the exact instance-segmentation mask:
  CA-DFDS     GPU CIECAM02 covariance (cadfds_gpu, = cadfds_core to 1e-13), paper weights, curve `opt`
  STMAP       f/1.4 + f/22 grayscale pair inside the mask bounding box, curve `stmap`        (scripts/stmap_eval.py)
  UniDepthV2  median metric depth inside the mask, linear calibration `unidepth_lin`          (baselines/deep_worker.py)
  Depth Pro   median metric depth inside the mask, linear calibration `depthpro_lin`
All curves are the existing ones in results/calibration_methods.json (calibration set white+gray+black, 1.0–7.0 m);
nothing is refitted on these sequences. Per-frame CA-DFDS time (GPU, mask crop) is recorded for the FPS overlay.
Also saves a 512×384 float16 depth map per frame and model to logs/scratch/continuous_cache/ (for the videos).

Output: results/demo/{C-J1_continuous|C-L1_applications}/<scenario>/per_frame.csv + summary.json
Usage (repo root, torch env): HF_HUB_OFFLINE=1 ../.venv/Scripts/python.exe scripts/eval_continuous.py [S1_approach ...]
"""
import os, sys, csv, json, time, glob
import numpy as np
import cv2
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'baselines')); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import cadfds_core as C
from cadfds_gpu import CIECAM02GPU
from stmap_eval import stmap_sigma
import deep_worker as W

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
SRC = os.path.join(DATA, 'continuous')
DEMO = os.path.join(ROOT, 'results', 'demo')


def out_dir(scen):
    """S1–S3 = C-J1 scenario wall, S4/S5 = C-L1 applications (DEMO_ASSETS §5)."""
    return os.path.join(DEMO, 'C-L1_applications' if scen[:2] in ('S4', 'S5') else 'C-J1_continuous', scen)
CACHE = os.path.join(ROOT, 'logs', 'scratch', 'continuous_cache')
CAL = json.load(open(os.path.join(ROOT, 'results', 'calibration_methods.json'), encoding='utf-8'))
poly = lambda k, x: float(np.polyval(CAL[k]['coef_cm'], x)) / 100 if np.isfinite(x) else np.nan
METHODS = ('cadfds', 'stmap', 'unidepth', 'depthpro')


def rmse(e):
    e = np.asarray(e, float); e = e[np.isfinite(e)]
    return float(np.sqrt((e ** 2).mean())) if len(e) else None


def run(scen, gpu):
    d = os.path.join(SRC, scen)
    frames = list(csv.DictReader(open(os.path.join(d, 'frames.csv'), encoding='utf-8')))
    meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
    out = out_dir(scen); os.makedirs(out, exist_ok=True)
    cache = os.path.join(CACHE, scen); os.makedirs(cache, exist_ok=True)
    tmp_m = os.path.join(cache, '_mask.npy')
    rows = []; t0 = time.time()
    for fr in frames:
        k = int(fr['frame']); rf = os.path.join(d, 'R', f'f{k:04d}.png'); lf = os.path.join(d, 'L', f'f{k:04d}.png')
        img = cv2.imread(rf); m = cv2.imread(os.path.join(d, 'mask', f'f{k:04d}.png'), cv2.IMREAD_GRAYSCALE) > 0
        gt = float(fr['gt_m']); r = dict(frame=k, time_s=fr['time_s'], segment=fr['segment'], color=fr['color'], gt_m=gt, mask_px=int(m.sum()))
        if m.sum() < 50:
            rows.append(r); continue
        # CA-DFDS (GPU), timed: read is excluded, crop + covariance + curve included
        torch.cuda.synchronize(); ts = time.perf_counter()
        ci, cm = C.crop_to_mask(img, m)
        s = C.sigma_eq5(gpu.cov_from_bgr(ci, cm), CAL['opt']['weights'])
        p = poly('opt', s); torch.cuda.synchronize(); r['cadfds_ms'] = round(1000 * (time.perf_counter() - ts), 2)
        r['cadfds_sigma'] = round(float(s), 5); r['cadfds_m'] = round(p, 4)
        # STMAP
        g1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); g2 = cv2.imread(lf, cv2.IMREAD_GRAYSCALE)
        ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        ss = stmap_sigma(g1[y0:y1, x0:x1], g2[y0:y1, x0:x1]); r['stmap_sigma'] = round(ss, 6); r['stmap_m'] = round(poly('stmap', ss), 4)
        # deep models
        np.save(tmp_m, m.astype(np.uint8))
        for mdl in ('unidepth', 'depthpro'):
            o = W.depth(mdl, rf, tmp_m, return_map=True)
            r[f'{mdl}_raw_m'] = round(o['median_m'], 4); r[f'{mdl}_m'] = round(poly(mdl + '_lin', o['median_m']), 4); r[f'{mdl}_ms'] = round(o['ms'], 1)
            np.save(os.path.join(cache, f'{mdl}_f{k:04d}.npy'), cv2.resize(o['map'], (512, 384), interpolation=cv2.INTER_AREA).astype(np.float16))
        for mt in METHODS:
            r[f'{mt}_err_m'] = round(r[f'{mt}_m'] - gt, 4)
        rows.append(r)
        if k % 50 == 0:
            print(f'{scen} f{k:04d} gt={gt:.2f} ca={r["cadfds_m"]:.2f} st={r["stmap_m"]:.2f} uni={r["unidepth_m"]:.2f} dp={r["depthpro_m"]:.2f} ({time.time() - t0:.0f}s)', flush=True)
    if os.path.exists(tmp_m):
        os.remove(tmp_m)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out, 'per_frame.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if 'cadfds_m' in r]
    gts = np.array([r['gt_m'] for r in ok])
    summ = dict(scenario=scen, title=meta['title'], frames=len(rows), frames_evaluated=len(ok), fps=meta['fps'],
                duration_s=round(len(rows) / meta['fps'], 2), gt_range_m=[round(float(gts.min()), 3), round(float(gts.max()), 3)],
                colors=list(meta['colors']), cam_z_m=meta['cam_z'], side_cars=meta['side_cars'],
                rmse_m={mt: round(rmse([r[f'{mt}_err_m'] for r in ok]), 4) for mt in METHODS},
                mae_m={mt: round(float(np.nanmean([abs(r[f'{mt}_err_m']) for r in ok])), 4) for mt in METHODS},
                rmse_by_color_m={c: {mt: round(rmse([r[f'{mt}_err_m'] for r in ok if r['color'] == c]), 4) for mt in METHODS} for c in meta['colors']},
                rmse_le_3_7m={mt: rmse([r[f'{mt}_err_m'] for r in ok if r['gt_m'] <= 3.7]) for mt in METHODS},
                rmse_gt_3_7m={mt: rmse([r[f'{mt}_err_m'] for r in ok if r['gt_m'] > 3.7]) for mt in METHODS},
                cadfds_ms_median=round(float(np.median([r['cadfds_ms'] for r in ok])), 2),
                deep_ms_median={mdl: round(float(np.median([r[f'{mdl}_ms'] for r in ok])), 1) for mdl in ('unidepth', 'depthpro')},
                calibration='results/calibration_methods.json (opt, stmap, unidepth_lin, depthpro_lin; white+gray+black calibration set, not refitted)',
                source=f'<DATA>/continuous/{scen} (scripts/gen_continuous.py), meta.json copied here', hardware=torch.cuda.get_device_name(0))
    for k in ('rmse_le_3_7m', 'rmse_gt_3_7m'):
        summ[k] = {mt: (round(v, 4) if v is not None else None) for mt, v in summ[k].items()}
    json.dump(summ, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(scen, json.dumps(summ['rmse_m']), flush=True)


def main():
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    print('device', W.device(), flush=True)
    W.handle({'cmd': 'warmup', 'models': ['unidepth', 'depthpro']})
    gpu = CIECAM02GPU()
    gpu.cov_from_bgr(np.zeros((64, 64, 3), np.uint8), np.ones((64, 64), bool))      # warm-up
    scen = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(os.path.join(SRC, 'S*')))
    for s in scen:
        run(s, gpu)


if __name__ == '__main__':
    main()
