# -*- coding: utf-8 -*-
"""Issue #9: CIECAM02 vs grayscale on images RENDERED with camera gamma 1.0 in CARLA (not converted from 8-bit sRGB).

Data (scripts/gen_multivehicle.py --gamma, logs/scratch/gamma_render.sh): fire truck, same camera as get_dataset2.py, exact CARLA masks,
5 shots per distance; calibration white/gray/black 1.0–7.0 m, test red/green/blue/black 1.2–6.7 m (T01–T12, 7.2 m dropped as in the
paper protocol). Two renders under identical conditions: gamma 1.0 and the CARLA 0.10 default (the camera's `gamma` attribute is 1.2,
not 2.2 — the default output is not standard sRGB).
Pipelines (each calibrated on its own calibration set: per (colour, distance) mean, quadratic):
  std   = paper pipeline: sRGB decode → CIECAM02; grayscale = cv2 BGR2GRAY (0.299/0.587/0.114 on the encoded values)
  lin   = for gamma-1.0 images: NO sRGB decode (values already linear) → CIECAM02; grayscale = linear luminance 0.2126R+0.7152G+0.0722B
Methods: grayscale Laplacian σ, CA-DFDS paper weights, J only.
Output: results/gamma10_render.csv, results/gamma10_render_summary.json
Usage: ../.venv/Scripts/python.exe scripts/gamma10_eval.py
"""
import os, sys, csv, json, glob
import numpy as np
import cv2
import torch
import torch.nn.functional as Fnn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cadfds_core as C
from cadfds_gpu import CIECAM02GPU, _spow, _sdiv

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
MV = os.path.join(DATA, 'multivehicle')
W = {'cadfds': np.array(C.W_OPT), 'jonly': np.array([1.0, 0.0, 0.0])}


class G(CIECAM02GPU):
    def channels_lin(self, blur_rgb_u8):
        """same as channels() but WITHOUT the sRGB EOTF: input values are already linear light (gamma-1.0 render)."""
        v = blur_rgb_u8.to(self.dt) / 255.0
        rgb_p = v @ self.M.T
        R, Gc, B = self._compress(rgb_p, self.FL).unbind(-1)
        a = R - 12 * Gc / 11 + B / 11; b = (R + Gc - 2 * B) / 9
        hr = torch.atan2(b, a); h_deg = torch.rad2deg(hr) % 360
        e_t = 0.25 * (torch.cos(2 + h_deg * np.pi / 180) + 3.8)
        A = (2 * R + Gc + B / 20 - 0.305) * self.Nbb
        J = 100 * _spow(_sdiv(A, torch.full_like(A, self.Aw)), self.cz)
        t = ((50000 / 13) * 1.0 * self.Ncb) * _sdiv(e_t * torch.sqrt(a * a + b * b), R + Gc + 21 * B / 20)
        Cc = _spow(t, 0.9) * _spow(J / 100, 0.5) * self.Cfac
        J, Cc, hr = (torch.nan_to_num(x) for x in (J, Cc, hr))
        return torch.stack([J, Cc * torch.cos(hr), Cc * torch.sin(hr)])


def feats(g, img, m, lin):
    ci, cm = C.crop_to_mask(img, m)
    blur = cv2.GaussianBlur(ci, (3, 3), 0)
    x = torch.from_numpy(np.ascontiguousarray(blur[..., ::-1])).to(g.dev); mt = torch.from_numpy(cm).to(g.dev)
    cov = g.laplacian_cov(g.channels_lin(x) if lin else g.channels(x), mt).double().cpu().numpy()
    if lin:
        bf = blur.astype(np.float64); y = 0.0722 * bf[..., 0] + 0.7152 * bf[..., 1] + 0.2126 * bf[..., 2]
    else:
        y = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gray = float(cv2.Laplacian(y, cv2.CV_64F, ksize=3)[cm].std())
    return {'gray': gray, 'cadfds': float(np.sqrt(W['cadfds'] @ cov @ W['cadfds'])), 'jonly': float(np.sqrt(W['jonly'] @ cov @ W['jonly']))}


def load(g, tag, kind, colors, lin):
    out = []
    for c in colors:
        root = os.path.join(MV, f'{tag}_firetruck_{c}', f"{'Training' if kind == 'cal' else 'Test'}_dataset_Focus1500cm_f1.4_f22.0")
        for p, t, d in C.discover(root):
            if kind == 'test' and t > 12:
                continue
            img = C.imread(p); m = C.load_mask(os.path.join(root + '_mask', f'T{t}.npy'), img.shape)
            if m.sum() < 100:
                continue
            out.append(dict(color=c, t=t, gt=d / 100, **feats(g, img, m, lin)))
    return out


def main():
    g = G(); rows, summ = [], {}
    for tag, pipe in (('gdefault', 'std'), ('g1.0', 'std'), ('g1.0', 'lin')):
        cal = load(g, tag, 'cal', ('white', 'gray', 'black'), pipe == 'lin'); te = load(g, tag, 'test', ('red', 'green', 'blue', 'black'), pipe == 'lin')
        key = f'{tag}_{pipe}'; summ[key] = {}
        for meth in ('gray', 'cadfds', 'jonly'):
            X, Y = [], []
            for c in ('white', 'gray', 'black'):
                for d in sorted({r['gt'] for r in cal}):
                    v = [r[meth] for r in cal if r['color'] == c and r['gt'] == d]
                    if v:
                        X.append(np.mean(v)); Y.append(d)
            co = np.polyfit(X, Y, 2); pr = np.polyval(co, X); r2 = 1 - ((np.array(Y) - pr) ** 2).sum() / ((np.array(Y) - np.mean(Y)) ** 2).sum()
            e_all = np.array([np.polyval(co, r[meth]) - r['gt'] for r in te])
            res = dict(rmse_m=round(float(np.sqrt(np.mean(e_all ** 2))), 4), calib_r2=round(float(r2), 4), n=len(e_all))
            for c in ('red', 'green', 'blue', 'black'):
                e = np.array([np.polyval(co, r[meth]) - r['gt'] for r in te if r['color'] == c])
                res[c] = round(float(np.sqrt(np.mean(e ** 2))), 4)
            summ[key][meth] = res
            rows.append(dict(render=tag, pipeline=pipe, method=meth, **{k: v for k, v in res.items()}))
        print(key, json.dumps(summ[key]), flush=True)
    with open(os.path.join(ROOT, 'results', 'gamma10_render.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(results=summ, note='gdefault = CARLA 0.10 default camera gamma (attribute value 1.2); g1.0 = gamma 1.0 render. '
                                      'std = paper pipeline (sRGB decode); lin = no decode, linear-luminance grayscale. Exact CARLA masks, 5 shots.'),
              open(os.path.join(ROOT, 'results', 'gamma10_render_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
