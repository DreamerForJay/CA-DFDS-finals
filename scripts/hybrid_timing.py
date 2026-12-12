# -*- coding: utf-8 -*-
"""Conditional-execution timing of the near/far hybrid (issue #17, follows #2 / RESULTS supplement V).

Per test image (480, hand masks), RTX 5080, GPU fp32, 10 warm-up images not counted; timing includes the PNG read and excludes the
mask (hand mask loaded outside the timer), as in supplement M.
  cadfds    read → CA-DFDS (crop, blur, CIECAM02, Laplacian covariance, curve) only
  always    read → CA-DFDS → UniDepthV2 every image (= the 99.7 ms estimate of supplement V, now measured end to end)
  A_cond    CA-DFDS first; UniDepthV2 only if the CA-DFDS estimate ≥ T (4.95 m, from hybrid_summary.json, not re-tuned)
  B_cond    CA-DFDS first; UniDepthV2 only if the CA-DFDS estimate > d0 (2.0 m). Note: B's weight is 1 above d1 = 6.1 m, so the
            output there IS UniDepthV2 — the model is needed for every estimate above d0, not only inside 2.0–6.1 m.
UniDepthV2: same call as baselines/deep_worker.depth (official weights, K from the 40 mm lens), median inside the mask,
linear calibration `unidepth_lin`. The four strategies are timed in separate passes over the same images.
Output: results/hybrid_timing.csv, results/hybrid_timing_summary.json, results/fig_17_hybrid_timing.png
Usage (repo root, torch env): HF_HUB_OFFLINE=1 ../.venv/Scripts/python.exe scripts/hybrid_timing.py
"""
import os, sys, csv, json, time
import numpy as np
import cv2
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'baselines'))
import cadfds_core as C
from cadfds_gpu import CIECAM02GPU
import deep_worker as W

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
DS = 'Test_dataset_Focus1500cm_f1.4_f22.0'
MASK = os.path.join(DATA, 'firetruck_black', DS + '_mask')
CAL = json.load(open(os.path.join(ROOT, 'results', 'calibration_methods.json'), encoding='utf-8'))
P = json.load(open(os.path.join(ROOT, 'results', 'hybrid_summary.json'), encoding='utf-8'))['params']
T, D0, D1 = P['A_threshold_m'], P['B_d0_m'], P['B_d1_m']
WARM = 10
sync = torch.cuda.synchronize


def plot(rows):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Arial']; plt.rcParams['font.size'] = 12
    fig, ax = plt.subplots(figsize=(9, 5))
    for s, col, lab, ls in (('cadfds', '#B03A2E', 'CA-DFDS（本研究）單獨', '-'), ('A_cond', '#2E7D4F', f'混合 A 條件執行（估測 ≥ {T} m 才跑 UniDepthV2）', '--'),
                            ('B_cond', '#5B7DB1', f'混合 B 條件執行（估測 > {D0} m 才跑 UniDepthV2）', '-.'), ('always', '#888888', '混合：每張都跑兩個模型', ':')):
        R = [r for r in rows if r['strategy'] == s]; ds = sorted({r['gt_m'] for r in R})
        ax.plot(ds, [np.median([r['ms'] for r in R if r['gt_m'] == d]) for d in ds], ls, marker='o', ms=4, color=col, lw=2.4 if s == 'cadfds' else 1.8, label=lab)
    ax.set_xlabel('真實距離 (m)'); ax.set_ylabel('每張處理時間 (ms，中位數)'); ax.grid(alpha=.3); ax.legend(fontsize=9.5, loc='lower right', framealpha=0.95); ax.set_ylim(bottom=0)
    fig.text(0.01, -0.03, '480 張（紅綠藍黑 × 1.2–6.7 m × 10）；RTX 5080，GPU fp32；含讀圖、不含遮罩；暖機 10 張不計。', fontsize=10, color='#555')
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'fig_17_hybrid_timing.png'), dpi=300, bbox_inches='tight', facecolor='white')


def main():
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    dev = W.device(); net = W.get_unidepth(); G = CIECAM02GPU(dtype=torch.float32)
    items = []
    for c in ('red', 'green', 'blue', 'black'):
        for p, t, d in C.discover(os.path.join(DATA, f'firetruck_{c}', DS)):
            mp = C.find_mask([MASK], t)
            if mp:
                items.append((c, t, d / 100, p, np.load(mp) > 0))
    assert len(items) == 480

    def cadfds(img, m):
        ci, cm = C.crop_to_mask(img, m)
        s = C.sigma_eq5(G.cov_from_bgr(ci, cm), CAL['opt']['weights'])
        return float(np.polyval(CAL['opt']['coef_cm'], s)) / 100

    def unidepth(img, m):
        H, Wd = img.shape[:2]; fpx = W.f_px(Wd)
        K = torch.tensor([[fpx, 0, Wd / 2], [0, fpx, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
        with torch.no_grad():
            x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).to(dev)
            dmap = net.infer(x, K)['depth'].squeeze().float()
        if dmap.shape != (H, Wd):
            dmap = torch.nn.functional.interpolate(dmap[None, None], (H, Wd), mode='bilinear')[0, 0]
        v = dmap[torch.from_numpy(m).to(dev)]; med = float(v[torch.isfinite(v)].median())
        return float(np.polyval(CAL['unidepth_lin']['coef_cm'], med)) / 100

    def run(strategy):
        out = []
        for i, (c, t, gt, p, m) in enumerate(items[:WARM] + items):
            sync(); t0 = time.perf_counter()
            img = C.imread(p); ca = cadfds(img, m); called = False
            if strategy == 'cadfds':
                pred = ca
            elif strategy == 'always':
                u = unidepth(img, m); called = True
                pred = (1 - np.clip((ca - D0) / (D1 - D0), 0, 1)) * ca + np.clip((ca - D0) / (D1 - D0), 0, 1) * u
            elif strategy == 'A_cond':
                if ca >= T:
                    pred = unidepth(img, m); called = True
                else:
                    pred = ca
            else:   # B_cond
                w = float(np.clip((ca - D0) / (D1 - D0), 0, 1))
                if w > 0:
                    u = unidepth(img, m); called = True; pred = (1 - w) * ca + w * u
                else:
                    pred = ca
            sync(); ms = 1000 * (time.perf_counter() - t0)
            if i >= WARM:
                out.append(dict(color=c, t=t, gt_m=gt, strategy=strategy, unidepth_called=int(called), pred_m=round(pred, 4),
                                err_m=round(pred - gt, 4), ms=round(ms, 2)))
        return out

    rows = []
    for s in ('cadfds', 'always', 'A_cond', 'B_cond'):
        rows += run(s); print(s, 'done', flush=True)
    with open(os.path.join(ROOT, 'results', 'hybrid_timing.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = {}
    for s in ('cadfds', 'always', 'A_cond', 'B_cond'):
        R = [r for r in rows if r['strategy'] == s]; d = {}
        for nm, sel in (('all', R), ('near_le3_7', [r for r in R if r['gt_m'] <= 3.7]), ('far_gt3_7', [r for r in R if r['gt_m'] > 3.7])):
            ms = np.array([r['ms'] for r in sel]); e = np.array([r['err_m'] for r in sel])
            d[nm] = dict(n=len(sel), mean_ms=round(float(ms.mean()), 2), median_ms=round(float(np.median(ms)), 2), fps_mean=round(1000 / float(ms.mean()), 1),
                         unidepth_call_rate=round(float(np.mean([r['unidepth_called'] for r in sel])), 3), rmse_m=round(float(np.sqrt(np.mean(e ** 2))), 4))
        summ[s] = d
    summ['params'] = dict(A_threshold_m=T, B_d0_m=D0, B_d1_m=D1, hardware=torch.cuda.get_device_name(0),
                          note='includes PNG read, excludes mask; GPU fp32; 10 warm-up images; always = B blend computed with both models every image')
    json.dump(summ, open(os.path.join(ROOT, 'results', 'hybrid_timing_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    plot(rows)
    for s in ('cadfds', 'always', 'A_cond', 'B_cond'):
        a = summ[s]['all']; print(f"{s:8s} mean {a['mean_ms']:6.1f} ms  median {a['median_ms']:6.1f}  FPS {a['fps_mean']:5.1f}  uni {a['unidepth_call_rate']:.2f}  RMSE {a['rmse_m']:.3f}  "
                                  f"near {summ[s]['near_le3_7']['mean_ms']:.1f}/{summ[s]['near_le3_7']['unidepth_call_rate']:.2f}  far {summ[s]['far_gt3_7']['mean_ms']:.1f}/{summ[s]['far_gt3_7']['unidepth_call_rate']:.2f}")


if __name__ == '__main__':
    if '--plot-only' in sys.argv:
        rows = list(csv.DictReader(open(os.path.join(ROOT, 'results', 'hybrid_timing.csv'), encoding='utf-8-sig')))
        for r in rows:
            r['gt_m'] = float(r['gt_m']); r['ms'] = float(r['ms'])
        plot(rows)
    else:
        main()
