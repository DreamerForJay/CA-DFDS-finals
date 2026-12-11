# -*- coding: utf-8 -*-
"""Demo videos for the continuous CARLA sequences (C-J1 / C-L1 / C-B1 ②③ / C-M1 overlay).

Needs: <DATA>/continuous/<scenario>/ (scripts/gen_continuous.py) and per_frame.csv + summary.json
(scripts/eval_continuous.py, which also caches the depth maps in logs/scratch/continuous_cache/).
Every number drawn on a frame is read from that scenario's per_frame.csv / summary.json.

Per scenario folder (results/demo/C-J1_continuous/<S> or results/demo/C-L1_applications/<S>):
  video.mp4 / video_short.mp4      triptych: input + exact mask + CA-DFDS estimate | sharpness heat map (CIECAM02-weighted
                                   Laplacian) | estimate vs GT over time; bottom: side (third-person) and top-down views;
                                   corner: CA-DFDS GPU time per frame (C-M1)
  compare.mp4 / compare_short.mp4  1×4 synchronised: Depth Pro (2024) | UniDepthV2 (2025) | STMAP (1994) | CA-DFDS, each cell
                                   with that frame's estimate and error; per-frame |error| curve with a moving cursor;
                                   2 s end card with the sequence RMSE (= summary.json)
  poster.jpg, keyframes/k1..k4.png (print version), README.md
C-B1_camera_setup/camera_views.mp4: S1 camera view + side view + top view with 1–7 m ground ticks (projected with the
                                   recorded camera geometry in meta.json).
Usage (repo root, torch env, logs/bin/ffmpeg.exe): ../.venv/Scripts/python.exe scripts/make_continuous_assets.py [S1_approach ...]
"""
import os, sys, csv, json, glob, math, subprocess
import numpy as np
import cv2
import torch
import torch.nn.functional as Fnn
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cadfds_gpu import CIECAM02GPU

DATA = os.environ.get('CADFDS_DATA', r'D:\Carla-0.10.0-Win64-Shipping\Carla-0.10.0-Win64-Shipping\datas')
SRC = os.path.join(DATA, 'continuous')
DEMO = os.path.join(ROOT, 'results', 'demo')
CACHE = os.path.join(ROOT, 'logs', 'scratch', 'continuous_cache')
FFMPEG = os.environ.get('CADFDS_FFMPEG', os.path.join(ROOT, 'logs', 'bin', 'ffmpeg.exe'))
CAL = json.load(open(os.path.join(ROOT, 'results', 'calibration_methods.json'), encoding='utf-8'))
W, H, FPS = 1920, 1080, 30
FONT_R, FONT_B = r'C:\Windows\Fonts\msjh.ttc', r'C:\Windows\Fonts\msjhbd.ttc'
_fc = {}
BG, PANEL, LINE, TXT, SUB = (14, 22, 38), (24, 35, 56), (70, 88, 118), (238, 242, 250), (160, 175, 200)
COL = {'cadfds': (240, 180, 40), 'stmap': (70, 200, 160), 'unidepth': (90, 150, 255), 'depthpro': (190, 120, 240), 'gt': (255, 255, 255)}
NAME = {'cadfds': 'CA-DFDS（本作品）', 'stmap': 'STMAP（1994）', 'unidepth': 'UniDepthV2（2025）', 'depthpro': 'Depth Pro（2024）'}
ORDER = ('depthpro', 'unidepth', 'stmap', 'cadfds')
COLOR_ZH = {'red': '紅', 'green': '綠', 'blue': '藍', 'yellow': '黃', 'black': '黑', 'white': '白'}
TITLES = {
    'S1': ('S1 接近：後方車輛 6.7 → 1.2 m（倒車情境）', '連續 30 fps · 紅色消防車 · 相機高 0.8 m'),
    'S2': ('S2 前車往返：1.2 → 6.7 → 1.2 m', '連續 30 fps · 綠色消防車（未參與校正的車色）'),
    'S3': ('S3 多車色連續：紅／綠／藍／黃，各 6.7 → 1.2 m', '四種車色都不在校正集（校正只用白、灰、黑）'),
    'S4': ('S4 停車場：目標車 6.7 → 1.5 m，兩側有停放車輛', '遮罩只取正前方目標車（實例分割），側邊車輛不列入'),
    'S5': ('S5 倉儲 AGV：低視角相機 0.35 m，1.2–3.0 m 往返', '校正時相機高 0.8 m；本段相機高度不同，如實呈現'),
}


def F(size, bold=False):
    k = (size, bold)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _fc[k]


def err_col(e):
    a = abs(e)
    return (90, 210, 120) if a < 0.2 else (255, 170, 60) if a < 0.5 else (255, 90, 90)


def out_dir(scen):
    return os.path.join(DEMO, 'C-L1_applications' if scen[:2] in ('S4', 'S5') else 'C-J1_continuous', scen)


class Enc:
    def __init__(self, path):
        self.path = path
        self.p = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                                   '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '23', '-pix_fmt', 'yuv420p',
                                   '-movflags', '+faststart', path], stdin=subprocess.PIPE)

    def put(self, im, n=1):
        b = im.tobytes()
        for _ in range(n):
            self.p.stdin.write(b)

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError('ffmpeg failed ' + self.path)


def pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def fitbgr(a, w, h):
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)


def rbox(d, b, fill=PANEL, outline=None, width=2, r=12):
    d.rounded_rectangle(b, r, fill=fill, outline=outline, width=width)


def header(d, title, sub):
    d.text((40, 22), title, font=F(34, True), fill=TXT)
    d.text((40, 70), sub, font=F(20), fill=SUB)


# ------------------------------------------------------------------ per-frame pieces
class Heat:
    """|w·∇²(J, a_c, b_c)| inside the mask, full resolution on the GPU (same channels as cadfds_gpu)."""
    def __init__(self):
        self.g = CIECAM02GPU(dtype=torch.float32); self.w = torch.tensor(CAL['opt']['weights'], device='cuda', dtype=torch.float32)

    def __call__(self, img):
        blur = cv2.GaussianBlur(img, (3, 3), 0)
        ch = self.g.channels(torch.from_numpy(np.ascontiguousarray(blur[..., ::-1])).cuda())
        x = Fnn.pad(ch.unsqueeze(0), (1, 1, 1, 1), mode='reflect')
        L = Fnn.conv2d(x, self.g.lap.to(x.dtype), groups=3)[0]
        return torch.abs((L * self.w.view(3, 1, 1)).sum(0)).cpu().numpy()


def heat_vis(lap, m, img, vmax):
    v = np.sqrt(np.clip(lap / vmax, 0, 1))
    hm = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    out = (img * 0.25).astype(np.uint8); out[m] = hm[m]
    return out


def depth_vis(dmap, shape, m, vmax=10.0):
    d = cv2.resize(dmap.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    vis = cv2.applyColorMap(((1 - np.clip(d / vmax, 0, 1)) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cs, -1, (255, 255, 255), 6)
    return vis


def mask_overlay(img, m, col=(90, 208, 138)):
    out = img.copy(); out[~m] = (out[~m] * 0.55).astype(np.uint8)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, col, 6)
    return out


def project(geo, P, kind):
    """world point -> pixel in the top / side observer camera (pinhole, CARLA axes: x fwd, y right, z up)."""
    ow, oh = geo['observer_size']
    if kind == 'top':
        C = np.array(geo['top_loc']); fwd = np.array(geo['fwd']); right = np.array(geo['right'])
        f = (ow / 2) / math.tan(math.radians(geo['top_fov'] / 2))
        d = C - P; depth = d[2]
        rel = P - C
        return ow / 2 + f * rel.dot(right) / depth, oh / 2 - f * rel.dot(fwd) / depth
    C = np.array(geo['side_loc']); yaw = math.radians(geo['side_yaw']); pitch = math.radians(geo['side_pitch'])
    fw = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    rt = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    up = np.cross(fw, rt)        # CARLA axes (x fwd, y right, z up): forward × right = image-up
    f = (ow / 2) / math.tan(math.radians(geo['side_fov'] / 2))
    rel = P - C; z = rel.dot(fw)
    return ow / 2 + f * rel.dot(rt) / z, oh / 2 - f * rel.dot(up) / z


def ticks_top(img, geo, gt=None):
    """draw 1–7 m distance ticks on the ground (from the measuring camera) and the camera position."""
    cam = np.array(geo['cam_loc']); fwd = np.array(geo['fwd']); right = np.array(geo['right']); gz = geo['ground_z']
    base = cam.copy(); base[2] = gz
    for dm in range(1, 8):
        a = base + dm * fwd - 1.6 * right; b = base + dm * fwd + 1.6 * right
        pa = tuple(int(v) for v in project(geo, a, 'top')); pb = tuple(int(v) for v in project(geo, b, 'top'))
        cv2.line(img, pa, pb, (255, 255, 255), 3)
        cv2.putText(img, f'{dm} m', (pb[0] + 10, pb[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
    pc = tuple(int(v) for v in project(geo, base, 'top'))
    cv2.circle(img, pc, 14, (240, 160, 40), -1)
    cv2.putText(img, 'camera', (pc[0] + 20, pc[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 160, 40), 3, cv2.LINE_AA)
    if gt is not None:
        a = base + gt * fwd - 1.9 * right; b = base + gt * fwd + 1.9 * right
        cv2.line(img, tuple(int(v) for v in project(geo, a, 'top')), tuple(int(v) for v in project(geo, b, 'top')), (240, 160, 40), 5)
    return img


def ticks_side(img, geo, gt=None):
    cam = np.array(geo['cam_loc']); fwd = np.array(geo['fwd']); gz = geo['ground_z']
    base = cam.copy(); base[2] = gz
    for dm in range(0, 8):
        p = tuple(int(v) for v in project(geo, base + dm * fwd, 'side'))
        cv2.line(img, (p[0], p[1] - 14), (p[0], p[1] + 14), (255, 255, 255), 3)
        cv2.putText(img, 'cam' if dm == 0 else f'{dm}', (p[0] - 14, p[1] + 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
    if gt is not None:      # measured span: camera -> rear bumper of the target
        p0 = tuple(int(v) for v in project(geo, base, 'side')); p1 = tuple(int(v) for v in project(geo, base + gt * fwd, 'side'))
        top = tuple(int(v) for v in project(geo, base + gt * fwd + np.array([0, 0, 3.2]), 'side'))
        cv2.line(img, p1, top, (240, 160, 40), 5)
        cv2.arrowedLine(img, (p0[0], p0[1] - 60), (p1[0], p1[1] - 60), (240, 160, 40), 5, tipLength=0.04)
        cv2.arrowedLine(img, (p1[0], p1[1] - 60), (p0[0], p0[1] - 60), (240, 160, 40), 5, tipLength=0.04)
    return img


def curve(d, box, rows, k, methods, ymax, err=False, title=''):
    x0, y0, x1, y1 = box
    rbox(d, box)
    d.text((x0 + 16, y0 + 10), title + ('　單位：m' if err else ''), font=F(20, True), fill=TXT)
    px0, py0, px1, py1 = x0 + 64, y0 + 48, x1 - 20, y1 - 40
    n = len(rows)
    X = lambda i: px0 + (px1 - px0) * i / max(n - 1, 1)
    Y = lambda v: py1 - (py1 - py0) * min(max(v, 0), ymax) / ymax
    for v in np.arange(0, ymax + 1e-6, 1 if ymax > 3 else 0.5):
        d.line([(px0, Y(v)), (px1, Y(v))], fill=(40, 52, 76), width=1)
        d.text((px0 - 10, Y(v)), f'{v:g}', font=F(15), fill=SUB, anchor='rm')
    d.text((px1, py1 + 22), '時間 →', font=F(15), fill=SUB, anchor='rm')
    if not err:
        pts = [(X(i), Y(r['gt_m'])) for i, r in enumerate(rows)]
        d.line(pts, fill=(200, 200, 200), width=2)
        pts_now = pts[:k + 1]
        if len(pts_now) > 1:
            d.line(pts_now, fill=COL['gt'], width=3)
    for mt in methods:
        key = f'{mt}_err_m' if err else f'{mt}_m'
        pts = [(X(i), Y(abs(r[key]) if err else r[key])) for i, r in enumerate(rows[:k + 1]) if r.get(key) is not None]
        if len(pts) > 1:
            d.line(pts, fill=COL[mt], width=4 if mt == 'cadfds' else 2)
    d.line([(X(k), py0), (X(k), py1)], fill=(255, 255, 255), width=1)


def load_rows(scen):
    rows = list(csv.DictReader(open(os.path.join(out_dir(scen), 'per_frame.csv'), encoding='utf-8-sig')))
    for r in rows:
        for k, v in list(r.items()):
            if k not in ('color',) and v not in ('', None):
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
            elif v == '':
                r[k] = None
        r['frame'] = int(r['frame'])
    return rows


def read(scen, sub, k, ext='png', flag=cv2.IMREAD_COLOR):
    return cv2.imread(os.path.join(SRC, scen, sub, f'f{k:04d}.{ext}'), flag)


# ------------------------------------------------------------------ videos
def triptych(scen, rows, summ, meta, heat):
    out = out_dir(scen); key = scen[:2]; title, sub = TITLES[key]
    os.makedirs(os.path.join(out, 'keyframes'), exist_ok=True)
    first = read(scen, 'R', 0); m0 = read(scen, 'mask', 0, flag=cv2.IMREAD_GRAYSCALE) > 0
    vmax = float(np.percentile(heat(first)[m0], 99)) if m0.any() else 50.0
    ymax = 7.5 if summ['gt_range_m'][1] > 3.5 else 4.0
    enc = Enc(os.path.join(out, 'video.mp4')); n = len(rows)
    keys = {int(round(q * (n - 1))) for q in (0.0, 0.33, 0.66, 1.0)}
    ms = [r['cadfds_ms'] for r in rows if r.get('cadfds_ms')]
    for i, r in enumerate(rows):
        k = r['frame']; img = read(scen, 'R', k); m = read(scen, 'mask', k, flag=cv2.IMREAD_GRAYSCALE) > 0
        im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im); header(d, title, sub)
        pw, ph = 600, 450
        im.paste(pil(fitbgr(mask_overlay(img, m), pw, ph)), (40, 112))
        im.paste(pil(fitbgr(heat_vis(heat(img), m, img, vmax), pw, ph)), (660, 112))
        d.text((50, 120), '輸入（f/1.4）＋車輛遮罩', font=F(18, True), fill=TXT, stroke_width=3, stroke_fill=(0, 0, 0))
        d.text((670, 120), '清晰度熱圖（CIECAM02 加權拉普拉斯）', font=F(18, True), fill=TXT, stroke_width=3, stroke_fill=(0, 0, 0))
        if r.get('cadfds_m') is not None:
            e = r['cadfds_m'] - r['gt_m']
            rbox(d, (52, 500, 628, 550), fill=(0, 0, 0), r=8)
            d.text((66, 525), f'CA-DFDS {r["cadfds_m"]:.2f} m', font=F(26, True), fill=COL['cadfds'], anchor='lm')
            d.text((330, 525), f'真實 {r["gt_m"]:.2f} m', font=F(22), fill=TXT, anchor='lm')
            d.text((490, 525), f'誤差 {e:+.2f}', font=F(22, True), fill=err_col(e), anchor='lm')
        curve(d, (1280, 112, 1880, 562), rows, i, ['cadfds'], ymax, title='估測距離（黃）vs 真實距離（白）')
        # observers
        side = ticks_side(read(scen, 'side', k, 'jpg'), meta['geometry'], r['gt_m']) if 'geometry' in meta else read(scen, 'side', k, 'jpg')
        top = ticks_top(read(scen, 'top', k, 'jpg'), meta['geometry'], r['gt_m']) if 'geometry' in meta else read(scen, 'top', k, 'jpg')
        im.paste(pil(fitbgr(side, 800, 450)), (40, 590)); im.paste(pil(fitbgr(top, 800, 450)), (860, 590))
        d.text((50, 598), '側面第三人稱視角（刻度：距相機 m）', font=F(18, True), fill=TXT, stroke_width=3, stroke_fill=(0, 0, 0))
        d.text((870, 598), '俯視（藍線 = 目標車尾真實位置）', font=F(18, True), fill=TXT, stroke_width=3, stroke_fill=(0, 0, 0))
        # C-M1 corner
        rbox(d, (1680, 590, 1880, 1040), fill=PANEL)
        d.text((1780, 618), '即時性', font=F(20, True), fill=TXT, anchor='mm')
        if r.get('cadfds_ms'):
            d.text((1780, 690), f'{r["cadfds_ms"]:.1f}', font=F(48, True), fill=COL['cadfds'], anchor='mm')
            d.text((1780, 735), 'ms / 幀', font=F(18), fill=SUB, anchor='mm')
            d.text((1780, 800), f'約 {1000 / r["cadfds_ms"]:.0f} FPS', font=F(26, True), fill=TXT, anchor='mm')
        d.text((1780, 880), 'CA-DFDS', font=F(16), fill=SUB, anchor='mm')
        d.text((1780, 904), 'GPU 版 CIECAM02', font=F(16), fill=SUB, anchor='mm')
        d.text((1780, 928), summ['hardware'].replace('NVIDIA GeForce ', ''), font=F(16), fill=SUB, anchor='mm')
        d.text((1780, 960), '不含讀檔與遮罩', font=F(14), fill=SUB, anchor='mm')
        d.text((1780, 1010), f'第 {i + 1}/{n} 幀', font=F(16), fill=SUB, anchor='mm')
        d.text((40, 1052), 'CARLA 模擬（Town10HD）· 對焦 15 m、f/1.4 · 遮罩為實例分割 · 校正曲線沿用白／灰／黑校正集（未針對本段重新校正）',
               font=F(16), fill=SUB)
        enc.put(im)
        if i == 0:
            im.save(os.path.join(out, 'poster.jpg'), quality=90)
        if i in keys:
            im.save(os.path.join(out, 'keyframes', f'k{sorted(keys).index(i) + 1}.png'))
    # end card
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im); header(d, title, sub)
    d.text((W / 2, 330), f'整段 {summ["frames_evaluated"]} 幀（{summ["duration_s"]} s）', font=F(34, True), fill=TXT, anchor='mm')
    d.text((W / 2, 450), f'CA-DFDS RMSE {summ["rmse_m"]["cadfds"]:.3f} m', font=F(64, True), fill=COL['cadfds'], anchor='mm')
    d.text((W / 2, 550), f'距離範圍 {summ["gt_range_m"][0]:.2f}–{summ["gt_range_m"][1]:.2f} m · 平均絕對誤差 {summ["mae_m"]["cadfds"]:.3f} m',
           font=F(28), fill=TXT, anchor='mm')
    d.text((W / 2, 620), f'每幀 CA-DFDS 計算中位數 {summ["cadfds_ms_median"]:.1f} ms（{summ["hardware"]}）', font=F(24), fill=SUB, anchor='mm')
    d.text((W / 2, 980), '數字來源：per_frame.csv／summary.json（scripts/eval_continuous.py）', font=F(18), fill=SUB, anchor='mm')
    enc.put(im, 2 * FPS); enc.close()


def compare(scen, rows, summ):
    out = out_dir(scen); key = scen[:2]; title, _ = TITLES[key]
    cache = os.path.join(CACHE, scen)
    enc = Enc(os.path.join(out, 'compare.mp4')); n = len(rows)
    ymax_err = max(1.0, min(4.0, float(np.ceil(np.nanmax([abs(r[f'{m}_err_m']) for r in rows for m in ORDER if r.get(f'{m}_err_m') is not None])))))
    for i, r in enumerate(rows):
        k = r['frame']; img = read(scen, 'R', k); m = read(scen, 'mask', k, flag=cv2.IMREAD_GRAYSCALE) > 0
        im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
        header(d, title + ' · 四方法同步比較', f'同一幀（第 {i + 1}/{n} 幀）· 真實距離 {r["gt_m"]:.2f} m · 深度模型套用線性校正（與 CA-DFDS 同一校正集）')
        cw, chh, gap = 450, 338, 20
        for j, mt in enumerate(ORDER):
            x = 40 + j * (cw + gap); y = 120
            if mt in ('unidepth', 'depthpro'):
                p = os.path.join(cache, f'{mt}_f{k:04d}.npy')
                vis = depth_vis(np.load(p), img.shape, m) if os.path.exists(p) else img
            elif mt == 'stmap':
                vis = img.copy(); ys, xs = np.nonzero(m)
                if len(xs):
                    cv2.rectangle(vis, (xs.min(), ys.min()), (xs.max(), ys.max()), (160, 200, 70), 8)
            else:
                vis = mask_overlay(img, m, (40, 180, 240))
            im.paste(pil(fitbgr(vis, cw, chh)), (x, y + 44))
            rbox(d, (x - 4, y - 4, x + cw + 4, y + 44 + chh + 104), fill=None, outline=COL['cadfds'] if mt == 'cadfds' else LINE,
                 width=5 if mt == 'cadfds' else 1)
            d.text((x + 10, y + 22), NAME[mt], font=F(22, True), fill=COL[mt], anchor='lm')
            v = r.get(f'{mt}_m')
            if v is not None:
                e = v - r['gt_m']
                d.text((x + 12, y + 44 + chh + 32), f'{v:.2f} m', font=F(36, True), fill=TXT, anchor='lm')
                d.text((x + cw - 12, y + 44 + chh + 32), f'誤差 {e:+.2f}', font=F(26, True), fill=err_col(e), anchor='rm')
                d.text((x + 12, y + 44 + chh + 76), {'stmap': 'f/1.4＋f/22 兩張影像', 'cadfds': '單張 f/1.4＋遮罩',
                                                      'unidepth': '單張影像，遮罩內中位數', 'depthpro': '單張影像，遮罩內中位數'}[mt],
                       font=F(16), fill=SUB, anchor='lm')
        curve(d, (40, 640, 1880, 1030), rows, i, list(ORDER), ymax_err, err=True, title='逐幀絕對誤差（游標 = 目前幀）')
        lx = 900
        for mt in ORDER:
            d.line([(lx, 668), (lx + 34, 668)], fill=COL[mt], width=5); d.text((lx + 42, 668), NAME[mt], font=F(16), fill=TXT, anchor='lm'); lx += 240
        d.text((40, 1052), 'CARLA 模擬 · 所有方法的校正曲線都來自同一組白／灰／黑校正集（results/calibration_methods.json）', font=F(16), fill=SUB)
        enc.put(im)
    # end card: sequence RMSE
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
    header(d, title + ' · 整段 RMSE', f'{summ["frames_evaluated"]} 幀，距離 {summ["gt_range_m"][0]:.2f}–{summ["gt_range_m"][1]:.2f} m')
    vals = summ['rmse_m']; vmax = max(vals.values()) * 1.15
    for j, mt in enumerate(ORDER):
        y = 260 + j * 150
        d.text((420, y + 40), NAME[mt], font=F(32, True), fill=COL[mt], anchor='rm')
        L = 1100 * vals[mt] / vmax
        d.rectangle((450, y + 10, 450 + L, y + 70), fill=COL[mt])
        d.text((470 + L, y + 40), f'{vals[mt]:.3f} m', font=F(32, True), fill=TXT, anchor='lm')
        lo, hi = summ['rmse_le_3_7m'][mt], summ['rmse_gt_3_7m'][mt]
        d.text((470 + L, y + 86), f'≤3.7 m: {lo:.3f}' + (f'   >3.7 m: {hi:.3f}' if hi is not None else ''), font=F(18), fill=SUB, anchor='lm')
    d.text((40, 1040), '數字來源：summary.json（scripts/eval_continuous.py）', font=F(18), fill=SUB)
    enc.put(im, 2 * FPS); enc.close()


def short(src, dst, n_frames):
    """≤ 15 s version for slides: speed up long sequences (setpts) so the whole motion stays visible."""
    dur = n_frames / FPS + 2
    f = min(1.0, 14.0 / dur)
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-i', src, '-filter:v', f'setpts={f:.4f}*PTS', '-r', str(FPS), '-an',
                    '-c:v', 'libx264', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', dst], check=True)
    return round(f, 4)


def camera_views(scen='S1_approach'):
    meta = json.load(open(os.path.join(SRC, scen, 'meta.json'), encoding='utf-8'))
    rows = list(csv.DictReader(open(os.path.join(SRC, scen, 'frames.csv'), encoding='utf-8')))
    out = os.path.join(DEMO, 'C-B1_camera_setup'); enc = Enc(os.path.join(out, 'camera_views.mp4'))
    geo = meta['geometry']
    for i, r in enumerate(rows):
        k = int(r['frame']); gt = float(r['gt_m'])
        im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
        header(d, '拍攝角度：相機裝在哪、看到什麼', f'相機在本車車頭（車輛中心前方 {meta["cam_x"]:.0f} m）、離地 {meta["cam_z"]} m，朝前；鏡頭 40 mm、f/1.4、對焦 15 m · 目標車 {gt:.2f} m')
        im.paste(pil(fitbgr(read(scen, 'R', k), 600, 450)), (40, 120))
        im.paste(pil(fitbgr(ticks_side(read(scen, 'side', k, 'jpg'), geo, gt), 1220, 686)), (660, 120))
        im.paste(pil(fitbgr(ticks_top(read(scen, 'top', k, 'jpg'), geo, gt), 600, 338)), (40, 600))
        d.text((50, 128), '① 相機視角（量測用影像）', font=F(20, True), fill=TXT, stroke_width=3, stroke_fill=(0, 0, 0))
        d.text((670, 128), '② 側面第三人稱（地面刻度：距相機 1–7 m；藍色箭頭 = 量測的距離：相機 → 前車車尾）', font=F(20, True), fill=TXT, stroke_width=3, stroke_fill=(0, 0, 0))
        d.text((50, 608), '③ 俯視全景（藍點 = 相機，藍線 = 目標車尾）', font=F(20, True), fill=TXT, stroke_width=3, stroke_fill=(0, 0, 0))
        d.text((670, 830), '測距端點：相機 → 前車「車尾」（不是車頭或車中心）。', font=F(26, True), fill=TXT)
        d.text((670, 875), '對焦平面在 15 m（畫面外）：車越近越模糊，CA-DFDS 由模糊程度推算距離。', font=F(22), fill=SUB)
        d.text((670, 925), f'目前距離 {gt:.2f} m（CARLA 真值）', font=F(30, True), fill=(240, 180, 40))
        d.text((40, 1052), 'CARLA 0.10 Town10HD · 與資料集相同的相機設定（scripts/gen_continuous.py）', font=F(16), fill=SUB)
        enc.put(im)
        if i == len(rows) // 2:
            im.save(os.path.join(out, 'camera_views.jpg'), quality=90)
    enc.close()
    short(os.path.join(out, 'camera_views.mp4'), os.path.join(out, 'camera_views_short.mp4'), len(rows))


def readme(scen, summ, speed):
    out = out_dir(scen); t, s = TITLES[scen[:2]]
    r = summ['rmse_m']
    txt = f"""# {t}

{s}

| 檔案 | 內容 |
|---|---|
| `video.mp4` | 三聯畫面（輸入＋遮罩＋估測｜清晰度熱圖｜估測 vs 真實曲線）＋側面與俯視視角＋每幀計算時間（C-M1）；片尾數據卡 2 s |
| `video_short.mp4` | 簡報用精華版（{'原速' if speed >= 1 else f'加速 {1 / speed:.1f} 倍'}，≤ 16 s） |
| `compare.mp4` / `compare_short.mp4` | 1×4 同步比較：Depth Pro（2024）、UniDepthV2（2025）、STMAP（1994）、CA-DFDS（加框）；逐幀誤差曲線＋游標；片尾 RMSE 卡 |
| `poster.jpg`、`keyframes/` | 首幀與列印版 4 張關鍵影格 |
| `per_frame.csv` | 每幀：真實距離、四方法估測與誤差、σ、計算時間 |
| `summary.json`、`meta.json` | 整段數字、CARLA 設定 |

## 數字（{summ['frames_evaluated']} 幀，{summ['gt_range_m'][0]:.2f}–{summ['gt_range_m'][1]:.2f} m）

| 方法 | RMSE (m) | ≤ 3.7 m | > 3.7 m |
|---|---|---|---|
""" + '\n'.join(f"| {NAME[m]} | {r[m]:.3f} | {summ['rmse_le_3_7m'][m] if summ['rmse_le_3_7m'][m] is not None else '—'} | {summ['rmse_gt_3_7m'][m] if summ['rmse_gt_3_7m'][m] is not None else '—'} |" for m in ('cadfds', 'unidepth', 'stmap', 'depthpro')) + f"""

CA-DFDS 每幀計算時間中位數 {summ['cadfds_ms_median']} ms（GPU 版 CIECAM02，{summ['hardware']}，只算遮罩範圍的裁切，不含讀檔與遮罩）。

## 設定與限制

- CARLA 0.10 Town10HD 連續渲染 30 fps：與資料集相同的相機（40 mm、f/1.4＋f/22、對焦 15 m、2048×1536、相機高 {summ['cam_z_m']} m），目標車逐幀平移（kinematic），量測相機關閉動態模糊。
- 遮罩為 CARLA 實例分割（取畫面中央三分之一內像素最多的車），不是手繪也不是 YOLO／SAM。
- 四個方法的校正曲線都沿用 `results/calibration_methods.json`（白＋灰＋黑校正集，1.0–7.0 m），**沒有**針對本段重新校正。
- 與 480 張評測集是不同的資料，數字不要混在一起比較。

## 產生方式

```bash
../venv-carla/Scripts/python.exe scripts/gen_continuous.py {scen[:2]}          # CARLA server 需先啟動
HF_HUB_OFFLINE=1 ../.venv/Scripts/python.exe scripts/eval_continuous.py {scen}
../.venv/Scripts/python.exe scripts/make_continuous_assets.py {scen}
```
"""
    open(os.path.join(out, 'README.md'), 'w', encoding='utf-8').write(txt)


def main():
    args = sys.argv[1:]
    scens = [a for a in args if a.startswith('S')] or sorted(os.path.basename(p) for p in glob.glob(os.path.join(SRC, 'S*')))
    heat = Heat()
    for scen in scens:
        rows = load_rows(scen); out = out_dir(scen)
        summ = json.load(open(os.path.join(out, 'summary.json'), encoding='utf-8'))
        meta = json.load(open(os.path.join(SRC, scen, 'meta.json'), encoding='utf-8'))
        rows = [r for r in rows if r.get('cadfds_m') is not None]
        triptych(scen, rows, summ, meta, heat)
        sp = short(os.path.join(out, 'video.mp4'), os.path.join(out, 'video_short.mp4'), len(rows))
        compare(scen, rows, summ)
        short(os.path.join(out, 'compare.mp4'), os.path.join(out, 'compare_short.mp4'), len(rows))
        readme(scen, summ, sp)
        print(scen, 'done', flush=True)
    if '--no-camera' not in args and os.path.exists(os.path.join(SRC, 'S1_approach', 'meta.json')):
        if 'geometry' in json.load(open(os.path.join(SRC, 'S1_approach', 'meta.json'), encoding='utf-8')):
            camera_views()
            print('camera_views done', flush=True)


if __name__ == '__main__':
    main()
