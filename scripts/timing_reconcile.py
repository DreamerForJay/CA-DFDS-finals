# -*- coding: utf-8 -*-
"""Issue #18: why do three "GPU, includes image read, excludes mask" timings differ (70.9 / 79.8 / 75.1 ms)?

Same RTX 5080, same commit, same 30 red test images (the 30 + 3 warm-up selection of supplement M / scripts/m3_timing_full_pipeline.items()).
Each protocol is run twice in the same process; the first pass is discarded (≥ 30 extra warm-up images), the second is reported.
  M   scripts/m3_timing_full_pipeline.run_gpu()   — original code; variants gpu_fp32_full (slide number) and gpu_fp32_crop
  AB  scripts/timing_platforms.timing(Pipe('cuda'), 'exact') — original code (crop, fp32, mask load inside the total)
  AG  scripts/hybrid_timing.py strategy 'cadfds'   — same loop re-implemented on these 30 images (mask preloaded, timer = read + crop +
      blur + upload + CIECAM02 + Laplacian/cov + curve, one cuda sync at the end)
Output: results/timing_reconcile.json
Usage (repo root, torch env): ../.venv/Scripts/python.exe scripts/timing_reconcile.py
"""
import os, sys, json, time
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.argv = sys.argv[:1]                      # the imported scripts parse argv at import time in some cases
import cadfds_core as C
import m3_timing_full_pipeline as M3
import timing_platforms as TP
from cadfds_gpu import CIECAM02GPU


def ag_like(g, items):
    CAL = json.load(open(os.path.join(ROOT, 'results', 'calibration_methods.json'), encoding='utf-8'))
    recs = []
    for i, (p, t, d) in enumerate(items):
        m = C.load_mask(C.find_mask([M3.MASK], t))                       # preloaded, outside the timer (as hybrid_timing.py)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        img = C.imread(p); tr = time.perf_counter() - t0
        ci, cm = C.crop_to_mask(img, m if m.shape == img.shape[:2] else C.load_mask(C.find_mask([M3.MASK], t), img.shape))
        s = C.sigma_eq5(g.cov_from_bgr(ci, cm), CAL['opt']['weights']); np.polyval(CAL['opt']['coef_cm'], s)
        torch.cuda.synchronize(); tot = time.perf_counter() - t0
        if i >= M3.WARM:
            recs.append(dict(read=tr, total=tot))
    st = lambda k: dict(median_ms=round(float(np.median([r[k] for r in recs])) * 1000, 2), mean_ms=round(float(np.mean([r[k] for r in recs])) * 1000, 2))
    return dict(read=st('read'), total=st('total'), n=len(recs))


def main():
    items = M3.items(); assert len(items) == M3.N + M3.WARM
    out = {}
    for rep in range(2):
        m3 = M3.run_gpu()                                              # original supplement M code (4 variants)
        P = TP.Pipe('cuda'); tp = TP.timing(P, 'exact')                # original supplement AB code
        ag = ag_like(CIECAM02GPU(dtype=torch.float32), items)
        if rep == 1:
            out = dict(
                M_fp32_full={k: m3['gpu_fp32_full'][k] for k in ('read', 'mask_load', 'crop', 'blur', 'upload', 'ciecam02', 'laplacian_cov', 'curve', 'total', 'fps')},
                M_fp32_crop={k: m3['gpu_fp32_crop'][k] for k in ('read', 'mask_load', 'crop', 'blur', 'upload', 'ciecam02', 'laplacian_cov', 'curve', 'total', 'fps')},
                AB_exact_cuda_median_ms=tp, AG_cadfds=ag)
        print('pass', rep, 'M full', m3['gpu_fp32_full']['total'], 'M crop', m3['gpu_fp32_crop']['total'], 'AB', tp['total_file'], 'AG', ag['total'], flush=True)
    out['protocols'] = {
        'M (slide p.18)': 'full frame (no crop); timer = read + mask load + blur + upload + CIECAM02 + Laplacian/cov + curve; sync around upload and CIECAM02; '
                          'mean over 30 images is the slide number (70.9 ms = 14.1 FPS), median also reported',
        'AB (#5)': 'crop to mask box; timer = read + mask load + crop + blur + (upload + CIECAM02) + Laplacian/cov + curve; median',
        'AG (#17)': 'crop; mask preloaded (NOT in timer); timer = read + crop + blur + upload + CIECAM02 + Laplacian/cov + curve; mean over all 480 '
                    'images (here re-run on the same 30)'}
    out['images'] = 'firetruck_red test, 30 images over T01–T12 (+3 warm-up), second pass of two'
    out['gpu'] = torch.cuda.get_device_name(0)
    json.dump(out, open(os.path.join(ROOT, 'results', 'timing_reconcile.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k not in ('protocols',)}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
