# -*- coding: utf-8 -*-
"""Inputs for issue #4 (vehicle-specific curve selection), torch env:
 1. YOLO11 class (largest vehicle detection, COCO car/truck/bus…) for every test image of every vehicle → results/vehicle_yolo_classes.csv
    (no detection → 'none'; at close range the car often fills the frame and YOLO finds nothing)
 2. texture_f22 for the fire truck calibration/test sets (same definition as scripts/m7_multivehicle_eval.py: grayscale Laplacian σ
    of the f/22 (L) image inside the mask crop) → features/texture_f22_firetruck_{cal,test}.npz (aligned with features/{cal,test}_<c>.npz paths)
Usage (repo root): ../.venv/Scripts/python.exe scripts/vehicle_select_prep.py
"""
import os, sys, csv, glob
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'baselines'))
import cadfds_core as C
import deep_worker as W

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
DS = 'Test_dataset_Focus1500cm_f1.4_f22.0'


def tex_for(npz, mask_dir):
    z = np.load(npz, allow_pickle=True); out = []
    for p, t in zip(z['path'], z['t']):
        p = str(p); mp = C.find_mask([mask_dir], int(t))
        if mp is None:                       # test T13 (7.2 m) has no hand mask
            out.append(np.nan); continue
        li = C.imread(p.replace(os.sep + 'R' + os.sep, os.sep + 'L' + os.sep).replace('/R/', '/L/').replace('\\R\\', '\\L\\'))
        m = C.load_mask(mp, li.shape); lc, lm = C.crop_to_mask(li, m); out.append(C.gray_sigma(lc, lm))
    return np.array(out)


def main():
    if '--texture-only' in sys.argv:
        return texture()
    W.device(); W.get_yolo()
    rows = []
    sets = [('firetruck', c, os.path.join(ROOT, 'features', f'test_{c}.npz')) for c in ('red', 'green', 'blue', 'black')]
    sets += [(os.path.basename(f)[3:].rsplit('_', 2)[0], os.path.basename(f).rsplit('_', 2)[1], f)
             for f in sorted(glob.glob(os.path.join(ROOT, 'features', 'mv_*_test.npz')))]
    for veh, color, f in sets:
        z = np.load(f, allow_pickle=True)
        for p, t, d in zip(z['path'], z['t'], z['dist_cm']):
            r = W.detect(str(p))['dets']
            rows.append(dict(vehicle=veh, color=color, t=int(t), dist_m=float(d) / 100, path=str(p),
                             yolo_cls=r[0]['cls'] if r else 'none', yolo_conf=round(r[0]['conf'], 3) if r else ''))
        print(veh, color, {c: sum(1 for x in rows if x['vehicle'] == veh and x['color'] == color and x['yolo_cls'] == c)
                           for c in sorted({x['yolo_cls'] for x in rows})}, flush=True)
    with open(os.path.join(ROOT, 'results', 'vehicle_yolo_classes.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    texture()


def texture():
    for kind, mask_dir, cols in (('cal', os.path.join(DATA, 'training', 'Training_dataset_mask'), ('white', 'gray', 'black')),
                                 ('test', os.path.join(DATA, 'firetruck_black', DS + '_mask'), ('red', 'green', 'blue', 'black'))):
        np.savez(os.path.join(ROOT, 'features', f'texture_f22_firetruck_{kind}.npz'),
                 **{c: tex_for(os.path.join(ROOT, 'features', f'{kind}_{c}.npz'), mask_dir) for c in cols})
        print('texture', kind, 'done', flush=True)


if __name__ == '__main__':
    main()
