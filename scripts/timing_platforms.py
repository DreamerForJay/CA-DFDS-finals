# -*- coding: utf-8 -*-
"""Platform timing + speed-ups for CA-DFDS (issue #5). Runs standalone on any machine with torch + opencv
(e.g. a laptop: copy the repo, point CADFDS_DATA at the images, run with --device cpu / cuda).

Timing protocol = supplement M (scripts/m3_timing_full_pipeline.py): red test set, 30 images spread over T01–T12, 3 warm-up
images not counted, hand masks; segments: read | mask load | crop | blur | CIECAM02 | Laplacian + masked covariance | curve.
Versions (all torch float32; device = cpu or cuda):
  exact      CIECAM02 computed per pixel (cadfds_gpu, = colour-science to 1e-13 in float64)
  lut256     CIECAM02 from a full 256³ table indexed by the blurred uint8 RGB — mathematically identical (input is 8-bit)
  lut65      65³ table + trilinear interpolation (17 MB) — has quantisation error, RMSE reported
  half       image and mask resized to 1024×768 (INTER_AREA / nearest) before the pipeline; needs its own calibration curve
  half+lut65
Each version is timed (a) from file (PNG read included) and (b) in memory (camera stream: image already decoded; read excluded).
RMSE: every version's σ is recomputed on the calibration set (white+gray+black, 390) and test set (480), the quadratic curve is
refitted on that version's calibration σ (per-distance mean, as build_calibrations.py), RMSE on 480 test images.
Output: results/timing_platforms.json (merged per device/host), console table.
Usage: ../.venv/Scripts/python.exe scripts/timing_platforms.py --device cuda [--rmse]   |   --device cpu
"""
import os, sys, json, time, argparse, platform
import numpy as np
import cv2
import torch
import torch.nn.functional as Fnn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cadfds_core as C
from cadfds_gpu import CIECAM02GPU

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
DS = 'Test_dataset_Focus1500cm_f1.4_f22.0'
TEST_MASK = os.path.join(DATA, 'firetruck_black', DS + '_mask')
CAL_MASK = os.path.join(DATA, 'training', 'Training_dataset_mask')
W = np.array(C.W_OPT)
CAL = json.load(open(os.path.join(ROOT, 'results', 'calibration_methods.json'), encoding='utf-8'))
VERSIONS = ['exact', 'lut256', 'lut65', 'half', 'half+lut65']
N, WARM = 30, 3
OUT = os.path.join(ROOT, 'results', 'timing_platforms.json')


class Pipe:
    def __init__(self, dev):
        self.dev = torch.device(dev)
        self.g = CIECAM02GPU(device=dev, dtype=torch.float32)
        self.lap = self.g.lap.float()
        self.lut = {}

    def build_lut(self, n):
        if n in self.lut:
            return
        v = torch.linspace(0, 255, n, device=self.dev).round().to(torch.uint8) if n == 256 else torch.linspace(0, 255, n, device=self.dev)
        r, g, b = torch.meshgrid(v, v, v, indexing='ij')
        rgb = torch.stack([r, g, b], -1).reshape(-1, 3)
        out = []
        for chunk in torch.split(rgb, 1 << 21):           # CIECAM02 of every grid colour (exact formula)
            out.append(self.g.channels(chunk.view(1, -1, 3).to(torch.uint8) if n == 256 else chunk.view(1, -1, 3)).reshape(3, -1))
        # channels() expects uint8 RGB → for n = 65 pass float values through the same formula
        self.lut[n] = torch.cat(out, 1).reshape(3, n, n, n).float().contiguous()

    def channels(self, rgb_u8, mode):
        if mode == 'exact':
            return self.g.channels(rgb_u8).float()
        if mode == 'lut256':
            L = self.lut[256]; idx = rgb_u8.long()
            return L[:, idx[..., 0], idx[..., 1], idx[..., 2]]
        L = self.lut[65]                                   # trilinear: grid_sample on (1, 3, D=r, H=g, W=b), coords x=b, y=g, z=r
        c = rgb_u8.float() / 255 * 2 - 1
        grid = torch.stack([c[..., 2], c[..., 1], c[..., 0]], -1).view(1, 1, *c.shape[:2], 3)
        return Fnn.grid_sample(L.unsqueeze(0), grid, mode='bilinear', align_corners=True)[0, :, 0]

    def sigma(self, img, m, mode):
        sync = torch.cuda.synchronize if self.dev.type == 'cuda' else (lambda: None)
        t = {}; t0 = time.perf_counter()
        if 'half' in mode:
            img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        ci, cm = C.crop_to_mask(img, m); t['crop'] = time.perf_counter() - t0; t0 = time.perf_counter()
        blur = cv2.GaussianBlur(ci, (3, 3), 0); t['blur'] = time.perf_counter() - t0; t0 = time.perf_counter()
        x = torch.from_numpy(np.ascontiguousarray(blur[..., ::-1])).to(self.dev); mt = torch.from_numpy(cm).to(self.dev)
        ch = self.channels(x, mode.replace('half+', '').replace('half', 'exact')); sync(); t['ciecam02'] = time.perf_counter() - t0; t0 = time.perf_counter()
        xx = Fnn.pad(ch.unsqueeze(0), (1, 1, 1, 1), mode='reflect')
        Lp = Fnn.conv2d(xx, self.lap, groups=3)[0]; V = Lp[:, mt]; V = V - V.mean(1, keepdim=True)
        cov = ((V @ V.T) / V.shape[1]).double().cpu().numpy(); t['lap_cov'] = time.perf_counter() - t0
        return float(np.sqrt(W @ cov @ W)), t


def items(base, mask_dir, n=None):
    it = [x for x in C.discover(base) if C.find_mask([mask_dir], x[1])]
    if n:
        step = max(1, len(it) // n); it = it[:WARM] + it[::step][:n]
    return it


def timing(P, mode):
    rec = {k: [] for k in ('read', 'mask', 'crop', 'blur', 'ciecam02', 'lap_cov', 'curve', 'total_file', 'total_memory')}
    for i, (p, t, d) in enumerate(items(os.path.join(DATA, 'firetruck_red', DS), TEST_MASK, N)):
        t0 = time.perf_counter(); img = C.imread(p); tr = time.perf_counter() - t0
        t0 = time.perf_counter(); m = C.load_mask(C.find_mask([TEST_MASK], t), img.shape); tm = time.perf_counter() - t0
        s, seg = P.sigma(img, m, mode)
        t0 = time.perf_counter(); np.polyval(CAL['opt']['coef_cm'], s); tc = time.perf_counter() - t0
        if i < WARM:
            continue
        rec['read'].append(tr); rec['mask'].append(tm); rec['curve'].append(tc)
        for k, v in seg.items():
            rec[k].append(v)
        mem = sum(seg.values()) + tc
        rec['total_memory'].append(mem); rec['total_file'].append(mem + tr + tm)
    return {k: round(float(np.median(v)) * 1000, 2) for k, v in rec.items()}


def rmse_all(P, modes):
    def feats(kind, cols):
        out = {m: [] for m in modes}; gt, col = [], []
        for c in cols:
            base = os.path.join(DATA, 'training', f'firetruck_{c}', DS) if kind == 'cal' else os.path.join(DATA, f'firetruck_{c}', DS)
            for p, t, d in items(base, CAL_MASK if kind == 'cal' else TEST_MASK):
                img = C.imread(p); m = C.load_mask(C.find_mask([CAL_MASK if kind == 'cal' else TEST_MASK], t), img.shape)
                for md in modes:
                    out[md].append(P.sigma(img, m, md)[0])
                gt.append(d / 100); col.append(c)
        return {k: np.array(v) for k, v in out.items()}, np.array(gt), np.array(col)
    cs, cg, cc = feats('cal', ('white', 'gray', 'black')); ts, tg, _ = feats('test', ('red', 'green', 'blue', 'black'))
    res = {}
    for md in modes:
        X, Y = [], []
        for c in ('white', 'gray', 'black'):
            for d in np.unique(cg):
                sel = (cc == c) & (cg == d); X.append(cs[md][sel].mean()); Y.append(d)
        co = np.polyfit(X, Y, 2); e = np.polyval(co, ts[md]) - tg
        res[md] = dict(rmse_m=round(float(np.sqrt(np.mean(e ** 2))), 4), n_test=len(e),
                       max_abs_sigma_diff_vs_exact=round(float(np.max(np.abs(ts[md] - ts['exact']))), 6) if 'half' not in md else None)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--device', default='cuda'); ap.add_argument('--rmse', action='store_true')
    ap.add_argument('--threads', type=int, default=0); a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    P = Pipe(a.device); t0 = time.time(); P.build_lut(256); P.build_lut(65)
    print(f'LUTs built {time.time() - t0:.1f}s', flush=True)
    hw = dict(host=platform.node(), cpu=platform.processor(), device=a.device, torch_threads=torch.get_num_threads(),
              gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else None, torch=torch.__version__, os=platform.platform())
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
        hw['cpu'] = winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()
    except Exception:
        pass
    tim = {md: timing(P, md) for md in VERSIONS}
    key = f"{hw['host']}|{a.device}" + (f"|{torch.get_num_threads()}threads" if a.device == "cpu" else "")
    allr = json.load(open(OUT, encoding='utf-8')) if os.path.exists(OUT) else {'platforms': {}}
    allr['platforms'][key] = dict(hardware=hw, timing_median_ms=tim, n_images=N, lut_memory_mb={'lut256': 3 * 256 ** 3 * 4 / 2 ** 20, 'lut65': round(3 * 65 ** 3 * 4 / 2 ** 20, 2)})
    if a.rmse:
        allr['rmse'] = rmse_all(P, VERSIONS); allr['rmse_device'] = key
    allr['note'] = ('median ms over 30 red test images (3 warm-up), hand masks; total_file includes PNG read + mask load, total_memory excludes both '
                    '(camera stream). RMSE: 480 test images, curve refitted per version on the 390-image calibration set.')
    json.dump(allr, open(OUT, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(hw, ensure_ascii=False))
    print('version'.ljust(12), 'file_ms  mem_ms  FPS(mem)  ciecam02  lap_cov  read')
    for md, r in tim.items():
        print(md.ljust(12), f"{r['total_file']:7.1f} {r['total_memory']:7.1f} {1000 / r['total_memory']:8.1f} {r['ciecam02']:9.2f} {r['lap_cov']:8.2f} {r['read']:5.1f}")
    if a.rmse:
        print(json.dumps(allr['rmse'], indent=1))


if __name__ == '__main__':
    main()
