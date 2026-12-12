# -*- coding: utf-8 -*-
"""Issue #12 videos from the continuous CARLA sequences (scripts/gen_continuous.py; same camera as get_dataset2.py).

--eval  (torch env) per frame, FULLY AUTOMATIC mask (deep_worker.auto: YOLO11 → SAM, box tracking between frames):
        CA-DFDS (GPU CIECAM02, paper weights, curve `opt`) and UniDepthV2 (median in the auto mask, `unidepth_lin`);
        mask IoU against the CARLA instance mask is logged as a quality check.
        approach_red  = S1 (red, 6.7 → 1.2 m, 300 frames)      → also on the 180°-rotated frames (auto mask re-found on the rotated image)
        approach_green / approach_blue = the green / blue segments of S3 (6.7 → 1.2 m, 90 frames each)
        → results/vid_12_<segment>.csv
--render 1920×1080 H.264 30 fps, white title card first (first frame = title):
        vid_12_birdseye.mp4 (third-person side view + top view, 1–7 m ground ticks, camera → rear-bumper span; = S1),
        vid_12_approach_{red,green,blue}.mp4, vid_12_rotation.mp4
No black continuous segment was rendered (S3 colours: red, green, blue, yellow).
Usage: ../.venv/Scripts/python.exe scripts/vid12.py --eval ; ../.venv/Scripts/python.exe scripts/vid12.py --samemask ; ../.venv/Scripts/python.exe scripts/vid12.py --render
"""
import os, sys, csv, json, time, subprocess
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'baselines')); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
SRC = os.path.join(DATA, 'continuous')
RES = os.path.join(ROOT, 'results')
TMP = os.path.join(ROOT, 'logs', 'scratch', 'vid12'); os.makedirs(TMP, exist_ok=True)
CAL = json.load(open(os.path.join(RES, 'calibration_methods.json'), encoding='utf-8'))
FFMPEG = os.environ.get('CADFDS_FFMPEG', os.path.join(ROOT, 'logs', 'bin', 'ffmpeg.exe'))
SEGS = {'approach_red': ('S1_approach', None, True), 'approach_green': ('S3_colors', 'green', False), 'approach_blue': ('S3_colors', 'blue', False)}


def frames(scen, color):
    rows = list(csv.DictReader(open(os.path.join(SRC, scen, 'frames.csv'), encoding='utf-8')))
    return [r for r in rows if color is None or r['color'] == color]


# ------------------------------------------------------------------ eval
def evaluate():
    import torch
    import deep_worker as W
    from cadfds_gpu import CIECAM02GPU
    import cadfds_core as C
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    W.device(); W.handle({'cmd': 'warmup', 'models': ['yolo', 'sam', 'unidepth']}); G = CIECAM02GPU()
    lin = lambda x: float(np.polyval(CAL['unidepth_lin']['coef_cm'], x)) / 100
    opt = lambda s: float(np.polyval(CAL['opt']['coef_cm'], s)) / 100

    def run(img_path, img, prev):
        mp = os.path.join(TMP, 'm.npy')
        a = W.auto(img_path, mp, prev)
        m = np.load(mp) > 0
        if m.sum() < 100:
            return None, a
        ci, cm = C.crop_to_mask(img, m)
        s = C.sigma_eq5(G.cov_from_bgr(ci, cm), CAL['opt']['weights'])
        u = W.depth('unidepth', img_path, mp)['median_m']
        return dict(sigma=float(s), cadfds_m=opt(s), unidepth_lin_m=lin(u), mask=m, src=a['source']), a

    for seg, (scen, color, rot) in SEGS.items():
        out, prev, prev_r = [], None, None
        for i, fr in enumerate(frames(scen, color)):
            k = int(fr['frame']); p = os.path.join(SRC, scen, 'R', f'f{k:04d}.png'); img = cv2.imread(p)
            gtm = cv2.imread(os.path.join(SRC, scen, 'mask', f'f{k:04d}.png'), 0) > 0
            r, a = run(p, img, prev); prev = a.get('mask_box')
            row = dict(time_s=round(i / 30, 4), frame=k, gt_m=float(fr['gt_m']), color=fr['color'])
            if r:
                iou = float((r['mask'] & gtm).sum() / max((r['mask'] | gtm).sum(), 1))
                row.update(cadfds_m=round(r['cadfds_m'], 4), cadfds_err_m=round(r['cadfds_m'] - row['gt_m'], 4),
                           unidepth_lin_m=round(r['unidepth_lin_m'], 4), unidepth_err_m=round(r['unidepth_lin_m'] - row['gt_m'], 4),
                           mask_source=r['src'], mask_iou_vs_carla=round(iou, 4))
                np.save(os.path.join(TMP, f'{seg}_mask_{k:04d}.npy'), np.packbits(r['mask']))
            if rot:
                ri = cv2.rotate(img, cv2.ROTATE_180); rp = os.path.join(TMP, 'rot.npy'); np.save(rp, ri)
                rr, ar = run(rp, ri, prev_r); prev_r = ar.get('mask_box')
                if rr:
                    row.update(rot_cadfds_m=round(rr['cadfds_m'], 4), rot_cadfds_err_m=round(rr['cadfds_m'] - row['gt_m'], 4),
                               rot_unidepth_lin_m=round(rr['unidepth_lin_m'], 4), rot_unidepth_err_m=round(rr['unidepth_lin_m'] - row['gt_m'], 4),
                               rot_mask_source=rr['src'])
                    np.save(os.path.join(TMP, f'{seg}_rotmask_{k:04d}.npy'), np.packbits(rr['mask']))
            out.append(row)
            if i % 50 == 0:
                print(seg, i, row, flush=True)
        keys = []
        for r in out:
            keys += [x for x in r if x not in keys]
        with open(os.path.join(RES, f'vid_12_{seg}.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(out)
    summarize()


def samemask():
    """CA-DFDS on the rotated frame with the ORIGINAL auto mask rotated as well (= same pixels, re-found segmentation removed),
    to separate the method (rotation-invariant by construction) from the detector (YOLO does not find an upside-down vehicle)."""
    import cadfds_core as C
    from cadfds_gpu import CIECAM02GPU
    G = CIECAM02GPU(); seg = 'approach_red'; path = os.path.join(RES, f'vid_12_{seg}.csv')
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    for r in rows:
        k = int(r['frame']); img = cv2.imread(os.path.join(SRC, 'S1_approach', 'R', f'f{k:04d}.png'))
        mp = os.path.join(TMP, f'{seg}_mask_{k:04d}.npy')
        if not os.path.exists(mp):
            continue
        m = np.unpackbits(np.load(mp))[:img.shape[0] * img.shape[1]].reshape(img.shape[:2]).astype(bool)
        ri, rm = cv2.rotate(img, cv2.ROTATE_180), cv2.rotate(m.astype(np.uint8), cv2.ROTATE_180) > 0
        ci, cm = C.crop_to_mask(ri, rm)
        v = float(np.polyval(CAL['opt']['coef_cm'], C.sigma_eq5(G.cov_from_bgr(ci, cm), CAL['opt']['weights']))) / 100
        r['rot_samemask_cadfds_m'] = round(v, 4); r['rot_samemask_cadfds_err_m'] = round(v - float(r['gt_m']), 4)
    keys = list(rows[0]) + [k for k in ('rot_samemask_cadfds_m', 'rot_samemask_cadfds_err_m') if k not in rows[0]]
    with open(path, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


def summarize():
    S = {}
    for seg in SEGS:
        rows = list(csv.DictReader(open(os.path.join(RES, f'vid_12_{seg}.csv'), encoding='utf-8-sig')))
        d = dict(frames=len(rows))
        for k in ('cadfds', 'unidepth', 'rot_cadfds', 'rot_unidepth', 'rot_samemask_cadfds'):
            e = np.array([float(r[f'{k}_err_m']) for r in rows if r.get(f'{k}_err_m')])
            if len(e):
                d[f'{k}_rmse_m'] = round(float(np.sqrt(np.mean(e ** 2))), 4); d[f'{k}_n'] = len(e)
        iou = [float(r['mask_iou_vs_carla']) for r in rows if r.get('mask_iou_vs_carla')]
        d['auto_mask_iou_median'] = round(float(np.median(iou)), 4); d['auto_mask_iou_min'] = round(float(np.min(iou)), 4)
        for col in ('mask_source', 'rot_mask_source'):
            src = [r[col] for r in rows if r.get(col)]
            if src:
                d[col + '_counts'] = {x: src.count(x) for x in sorted(set(src))}
        S[seg] = d
    json.dump(dict(segments=S, note='fully automatic masks (YOLO11 → SAM with tracking); curves opt / unidepth_lin from the white+gray+black '
                                    'calibration set (not refitted). Continuous CARLA sequences, see RESULTS supplement T.'),
              open(os.path.join(RES, 'vid_12_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(S, indent=1))


# ------------------------------------------------------------------ render
def render():
    from PIL import Image, ImageDraw, ImageFont
    import importlib.util
    spec = importlib.util.spec_from_file_location('mca', os.path.join(ROOT, 'scripts', 'make_continuous_assets.py'))
    mca = importlib.util.module_from_spec(spec); spec.loader.exec_module(mca)        # reuse projection / tick drawing
    FB, FR = r'C:\Windows\Fonts\msjhbd.ttc', r'C:\Windows\Fonts\msjh.ttc'
    font = lambda s, b=False: ImageFont.truetype(FB if b else FR, s)
    RED, GRY, BLU, INK, SUB = (176, 58, 46), (110, 110, 110), (31, 119, 180), (25, 30, 40), (95, 105, 120)
    W_, H_ = 1920, 1080

    class Enc:
        def __init__(s, path):
            s.p = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W_}x{H_}', '-r', '30', '-i', '-',
                                    '-c:v', 'libx264', '-crf', '22', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path], stdin=subprocess.PIPE)

        def put(s, im, n=1):
            b = im.tobytes()
            for _ in range(n):
                s.p.stdin.write(b)

        def close(s):
            s.p.stdin.close(); s.p.wait()

    def card(title, sub):
        im = Image.new('RGB', (W_, H_), 'white'); d = ImageDraw.Draw(im)
        d.text((W_ / 2, 470), title, font=font(60, True), fill=INK, anchor='mm')
        d.text((W_ / 2, 560), sub, font=font(30), fill=SUB, anchor='mm')
        d.text((W_ / 2, 1020), 'CA-DFDS（本研究）· CARLA 0.10 Town10HD · 40 mm、f/1.4、對焦 15 m、相機高 0.8 m', font=font(22), fill=SUB, anchor='mm')
        return im

    def pil(bgr, w, h):
        return Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))

    def curve(d, box, rows, i, series, ymax=7.5, title=''):
        x0, y0, x1, y1 = box; d.rectangle(box, outline=(200, 200, 200), width=2)
        d.text((x0 + 14, y0 + 10), title, font=font(22, True), fill=INK)
        px0, py0, px1, py1 = x0 + 56, y0 + 50, x1 - 16, y1 - 34; n = len(rows)
        X = lambda k: px0 + (px1 - px0) * k / max(n - 1, 1); Y = lambda v: py1 - (py1 - py0) * min(max(v, 0), ymax) / ymax
        for v in range(0, int(ymax) + 1):
            d.line([(px0, Y(v)), (px1, Y(v))], fill=(235, 235, 235)); d.text((px0 - 8, Y(v)), str(v), font=font(16), fill=SUB, anchor='rm')
        d.text((px1, py1 + 18), '時間 →', font=font(16), fill=SUB, anchor='rm'); d.text((x0 + 14, py0 - 4), '距離 (m)', font=font(16), fill=SUB)
        for key, col, w in series:
            pts = [(X(k), Y(float(r[key]))) for k, r in enumerate(rows[:i + 1]) if r.get(key)]
            if len(pts) > 1:
                d.line(pts, fill=col, width=w)
        d.line([(X(i), py0), (X(i), py1)], fill=(150, 150, 150), width=1)
        ly = y0 + 14; lx = x1 - 16
        for key, col, w in reversed(series):
            lab = {'gt_m': '真實', 'cadfds_m': 'CA-DFDS', 'rot_cadfds_m': 'CA-DFDS（旋轉）', 'unidepth_lin_m': 'UniDepthV2',
                   'rot_unidepth_lin_m': 'UniDepthV2（旋轉）'}[key]
            tw = d.textlength(lab, font=font(17)); d.line([(lx - tw - 46, ly + 10), (lx - tw - 12, ly + 10)], fill=col, width=4)
            d.text((lx - tw, ly), lab, font=font(17), fill=INK); lx -= tw + 70

    def overlay(img, m, col=(46, 58, 176)):
        out = img.copy(); out[~m] = (out[~m] * 0.5).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(out, cs, -1, col, 8)
        return out

    def ldmask(seg, kind, k, shape):
        p = os.path.join(TMP, f'{seg}_{kind}_{k:04d}.npy')
        return np.unpackbits(np.load(p))[:shape[0] * shape[1]].reshape(shape[:2]).astype(bool) if os.path.exists(p) else np.zeros(shape[:2], bool)

    summ = json.load(open(os.path.join(RES, 'vid_12_summary.json'), encoding='utf-8'))['segments']
    # V-a birdseye: side + top view with ticks, measured span
    meta = json.load(open(os.path.join(SRC, 'S1_approach', 'meta.json'), encoding='utf-8')); geo = meta['geometry']
    rows = frames('S1_approach', None)
    e = Enc(os.path.join(RES, 'vid_12_birdseye.mp4'))
    e.put(card('V-a　第三人稱與鳥瞰：相機與前車的相對位置', '前車由 6.7 m 連續接近到 1.2 m（30 fps 連續渲染）'), 45)
    for r in rows:
        k = int(r['frame']); gt = float(r['gt_m'])
        im = Image.new('RGB', (W_, H_), 'white'); d = ImageDraw.Draw(im)
        d.text((40, 24), 'V-a　第三人稱與鳥瞰視角', font=font(34, True), fill=INK)
        d.text((40, 72), f'相機在本車車頭、離地 0.8 m，朝前 · 量測距離 = 相機 → 前車車尾 · 目前 {gt:.2f} m（CARLA 真值）', font=font(22), fill=SUB)
        side = mca.ticks_side(cv2.imread(os.path.join(SRC, 'S1_approach', 'side', f'f{k:04d}.jpg')), geo, gt)
        top = mca.ticks_top(cv2.imread(os.path.join(SRC, 'S1_approach', 'top', f'f{k:04d}.jpg')), geo, gt)
        im.paste(pil(side, 1180, 664), (40, 130)); im.paste(pil(top, 660, 371), (1240, 130))
        im.paste(pil(cv2.imread(os.path.join(SRC, 'S1_approach', 'R', f'f{k:04d}.png')), 660, 495), (1240, 520))
        d.text((50, 800), '側面：地面刻度為距相機 1–7 m，藍色箭頭為量測的距離', font=font(22), fill=INK)
        d.text((1250, 1022), '右上：俯視（藍點 = 相機）　右下：同一時刻的相機畫面', font=font(18), fill=SUB)
        d.text((50, 850), f'{gt:.2f} m', font=font(80, True), fill=RED)
        e.put(im)
    e.close()
    # V-b approach per colour
    for seg, (scen, color, rot) in SEGS.items():
        rows = list(csv.DictReader(open(os.path.join(RES, f'vid_12_{seg}.csv'), encoding='utf-8-sig')))
        zh = {'red': '紅色', 'green': '綠色', 'blue': '藍色'}[seg.split('_')[1]]; sm = summ[seg]
        e = Enc(os.path.join(RES, f'vid_12_{seg}.mp4'))
        e.put(card(f'V-b　相機視角連續接近：{zh}消防車', f'每一幀：全自動遮罩（YOLO11 → SAM）→ CA-DFDS 估測　·　{len(rows)} 幀'), 45)
        for i, r in enumerate(rows):
            k = int(r['frame']); img = cv2.imread(os.path.join(SRC, scen, 'R', f'f{k:04d}.png')); m = ldmask(seg, 'mask', k, img.shape)
            im = Image.new('RGB', (W_, H_), 'white'); d = ImageDraw.Draw(im)
            d.text((40, 24), f'V-b　相機視角連續接近（{zh}車，f/1.4）', font=font(34, True), fill=INK)
            im.paste(pil(overlay(img, m), 1120, 840), (40, 100))
            if r.get('cadfds_m'):
                d.rectangle((60, 120, 620, 300), fill=(255, 255, 255))
                d.text((80, 130), f'真值　{float(r["gt_m"]):.2f} m', font=font(36), fill=INK)
                d.text((80, 182), f'估測　{float(r["cadfds_m"]):.2f} m', font=font(36, True), fill=RED)
                d.text((80, 234), f'誤差　{float(r["cadfds_err_m"]):+.2f} m', font=font(36), fill=INK)
            curve(d, (1190, 100, 1880, 620), rows, i, [('gt_m', (60, 60, 60), 3), ('cadfds_m', RED, 5)], title='估測 vs 真值')
            d.text((1190, 660), f'整段 CA-DFDS RMSE {sm["cadfds_rmse_m"]:.3f} m', font=font(30, True), fill=RED)
            d.text((1190, 710), f'全自動遮罩與 CARLA 精確遮罩 IoU 中位數 {sm["auto_mask_iou_median"]:.2f}', font=font(22), fill=SUB)
            d.text((1190, 750), f'第 {i + 1}／{len(rows)} 幀（30 fps）', font=font(22), fill=SUB)
            d.text((40, 1010), '數字取自 results/vid_12_' + seg + '.csv；校正曲線沿用白／灰／黑校正集（未重新校正）；CARLA 模擬', font=font(20), fill=SUB)
            e.put(im)
        e.close()
    # V-c rotation
    seg = 'approach_red'; rows = list(csv.DictReader(open(os.path.join(RES, f'vid_12_{seg}.csv'), encoding='utf-8-sig'))); sm = summ[seg]
    e = Enc(os.path.join(RES, 'vid_12_rotation.mp4'))
    e.put(card('V-c　影像旋轉 180° 前後', 'CA-DFDS 不受構圖影響；深度學習模型（UniDepthV2）會偏移'), 45)
    for i, r in enumerate(rows):
        k = int(r['frame']); img = cv2.imread(os.path.join(SRC, 'S1_approach', 'R', f'f{k:04d}.png')); ri = cv2.rotate(img, cv2.ROTATE_180)
        im = Image.new('RGB', (W_, H_), 'white'); d = ImageDraw.Draw(im)
        d.text((40, 24), f'V-c　原始 vs 旋轉 180°（真值 {float(r["gt_m"]):.2f} m）', font=font(34, True), fill=INK)
        for j, (ii, mk, pre, ttl) in enumerate([(img, 'mask', '', '原始'), (ri, 'rotmask', 'rot_', '旋轉 180°')]):
            x = 40 + j * 940; im.paste(pil(overlay(ii, ldmask(seg, mk, k, ii.shape)), 900, 506), (x, 90))
            d.text((x, 606), ttl, font=font(28, True), fill=INK)
            if r.get(f'{pre}cadfds_m'):
                d.text((x + 170, 606), f'CA-DFDS {float(r[pre + "cadfds_m"]):.2f} m', font=font(28, True), fill=RED)
                d.text((x + 520, 606), f'UniDepthV2 {float(r[pre + "unidepth_lin_m"]):.2f} m', font=font(28), fill=BLU)
        curve(d, (40, 660, 1880, 1000), rows, i, [('gt_m', (60, 60, 60), 3), ('unidepth_lin_m', BLU, 3), ('rot_unidepth_lin_m', (140, 190, 230), 3),
                                                   ('cadfds_m', RED, 5), ('rot_cadfds_m', (230, 150, 140), 3)], ymax=8.5, title='估測 vs 真值（原始與旋轉）')
        d.text((40, 1012), f'整段 RMSE：CA-DFDS 原始 {sm["cadfds_rmse_m"]:.3f} → 旋轉 {sm["rot_cadfds_rmse_m"]:.3f} m（遮罩在旋轉影像上重新自動產生）／'
                           f'{sm["rot_samemask_cadfds_rmse_m"]:.3f} m（同一遮罩）；UniDepthV2（線性校正）{sm["unidepth_rmse_m"]:.3f} → {sm["rot_unidepth_rmse_m"]:.3f} m', font=font(19), fill=SUB)
        d.text((40, 1044), 'CA-DFDS 本身對旋轉不變；旋轉後的誤差來自 YOLO 認不出倒立的車、改用備援框，遮罩不同所致。數字來源 results/vid_12_approach_red.csv', font=font(19), fill=SUB)
        e.put(im)
    e.close()
    for f in ('vid_12_birdseye.mp4', 'vid_12_approach_red.mp4', 'vid_12_approach_green.mp4', 'vid_12_approach_blue.mp4', 'vid_12_rotation.mp4'):
        print(f, round(os.path.getsize(os.path.join(RES, f)) / 2 ** 20, 1), 'MB')


if __name__ == '__main__':
    if '--eval' in sys.argv:
        evaluate()
    if '--samemask' in sys.argv:
        samemask(); summarize()
    if '--render' in sys.argv:
        render()
