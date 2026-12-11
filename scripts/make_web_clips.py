# -*- coding: utf-8 -*-
"""Short web clips (CA-DFDS repo gradio_demo/LAB_CAPTURE_REQUEST.md §3/§4) → <web>/docs/web_demo_supplement/clips/

Each clip answers one question; 720p H.264 yuv420p 30 fps faststart (1–5 MB target), JPG cover, clips.json entry
(purpose, duration, size, file size, source). Overlaid numbers come with a per-frame CSV. High-quality originals stay in
CA-DFDS-finals results/demo/ (1080p).
  1 gui_operation        怎麼操作  results/demo/C-G1_gui/gui_v3_walkthrough.mp4, cut to the near/mid/far part (real GUI run)
  2 camera_setup         怎麼架設  results/demo/C-B1_camera_setup/camera_views.mp4 (CARLA third person + camera view, S1)
  3 continuous_approach  怎麼使用  results/demo/C-J1_continuous/S1_approach/video.mp4 (continuous 30 fps, per-frame inference)
Usage: python scripts/make_web_clips.py [--web ../CA-DFDS]
"""
import os, sys, csv, json, subprocess, argparse, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, 'results', 'demo')
FF = os.environ.get('CADFDS_FFMPEG', os.path.join(ROOT, 'logs', 'bin', 'ffmpeg.exe'))
ap = argparse.ArgumentParser(); ap.add_argument('--web', default=os.path.join(os.path.dirname(ROOT), 'CA-DFDS')); a = ap.parse_args()
OUT = os.path.join(a.web, 'docs', 'web_demo_supplement', 'clips'); os.makedirs(OUT, exist_ok=True)


def probe_dur(p):
    r = subprocess.run([FF, '-i', p], capture_output=True, text=True, encoding='utf-8', errors='ignore').stderr
    h, m, s = r.split('Duration: ')[1].split(',')[0].split(':')
    return int(h) * 3600 + int(m) * 60 + float(s)


def clip(name, src, purpose, source, start=0.0, dur=None, crf=26):
    dst = os.path.join(OUT, name + '.mp4')
    cmd = [FF, '-y', '-loglevel', 'error', '-ss', f'{start}', '-i', src] + (['-t', f'{dur}'] if dur else []) + \
          ['-vf', 'scale=1280:720:flags=lanczos', '-r', '30', '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf),
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', dst]
    subprocess.run(cmd, check=True)
    while os.path.getsize(dst) > 5 * 2 ** 20 and crf < 34:          # keep ≤ 5 MB
        crf += 2; cmd[cmd.index('-crf') + 1] = str(crf); subprocess.run(cmd, check=True)
    subprocess.run([FF, '-y', '-loglevel', 'error', '-ss', '0.5', '-i', dst, '-frames:v', '1', '-q:v', '3', os.path.join(OUT, name + '.jpg')], check=True)
    return dict(id=name, file=f'clips/{name}.mp4', cover=f'clips/{name}.jpg', purpose=purpose, duration_s=round(probe_dur(dst), 2),
                size=[1280, 720], fps=30, file_size_mb=round(os.path.getsize(dst) / 2 ** 20, 2), crf=crf, source=source)


def main():
    out = []
    g = os.path.join(DEMO, 'C-G1_gui', 'gui_v3_walkthrough.mp4')
    if os.path.exists(g):
        log = json.load(open(os.path.join(DEMO, 'C-G1_gui', 'gui_v3_walkthrough_log.json'), encoding='utf-8'))
        caps = [e for e in log['log'] if e['caption'].startswith('換距離：6.2')]
        end = (caps[-1]['time_s'] + 0.3) if caps else 25.0
        out.append(clip('gui_operation', g, '怎麼操作：在新版 GUI v3 選資料集影像 → 自動遮罩（YOLO11 → SAM）→ 6 種方法同時估測；近 1.7 m、中 3.7 m、遠 6.2 m。',
                        'CA-DFDS-finals gui_new_v3.py --demo-record（實際執行畫面，只擷取 GUI 視窗）；完整版 results/demo/C-G1_gui/gui_v3_walkthrough.mp4',
                        start=0.0, dur=min(end, 25.0)))
    c = os.path.join(DEMO, 'C-B1_camera_setup', 'camera_views.mp4')
    if os.path.exists(c):
        out.append(clip('camera_setup', c, '怎麼架設：相機在本車前方、離地 0.8 m 朝前（40 mm、f/1.4、對焦 15 m）；距離量到前車「車尾」。側面與俯視視角和相機畫面同一時刻。',
                        'CA-DFDS-finals scripts/gen_continuous.py S1 + make_continuous_assets.py（CARLA 0.10 Town10HD）'))
    s = os.path.join(DEMO, 'C-J1_continuous', 'S1_approach')
    if os.path.exists(os.path.join(s, 'video.mp4')):
        out.append(clip('continuous_approach', os.path.join(s, 'video.mp4'), '怎麼使用：前車連續接近 6.7 → 1.2 m（30 fps 連續渲染），每一幀實際推論，顯示估測距離、真實距離與誤差。',
                        'CA-DFDS-finals results/demo/C-J1_continuous/S1_approach（per_frame.csv、summary.json）'))
        rows = list(csv.DictReader(open(os.path.join(s, 'per_frame.csv'), encoding='utf-8-sig')))
        with open(os.path.join(OUT, 'continuous_approach.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
            w = csv.writer(fh); w.writerow(['time_s', 'frame_id', 'gt_m', 'cadfds_estimate_m', 'error_m', 'unit'])
            for r in rows:
                if r.get('cadfds_m'):
                    w.writerow([r['time_s'], r['frame'], r['gt_m'], r['cadfds_m'], r['cadfds_err_m'], 'm'])
        out[-1]['per_frame_csv'] = 'clips/continuous_approach.csv'
        out[-1]['note'] = '影片最後 2 秒為整段數據卡（summary.json）。'
    json.dump(dict(generated=time.strftime('%Y-%m-%d %H:%M'), generator='CA-DFDS-finals/scripts/make_web_clips.py',
                   note='All CARLA simulation. Burned-in captions are Traditional Chinese.', clips=out),
              open(os.path.join(OUT, 'clips.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    for c_ in out:
        print(c_['id'], c_['duration_s'], 's', c_['file_size_mb'], 'MB')


if __name__ == '__main__':
    main()
