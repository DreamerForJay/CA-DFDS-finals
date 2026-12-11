# C-G1 GUI v3 操作錄影（DEMO_ASSETS C-G1、issue #7）— 2026-12-12

| 檔案 | 內容 |
|---|---|
| `gui_v3_walkthrough.mp4` | 57.6 s、1920×1080、30 fps（10 fps 擷取）。第一幀為標題；每段上方一行字幕 |
| `gui_v3_walkthrough_log.json` | 每個擷取畫面的時間、字幕、GUI 顯示的 CA-DFDS 估測、真實距離、CA-DFDS 計算時間、影片格號 |
| `../../gui_v3_light_{near_1.7m,mid_3.7m,far_6.2m}.png` | 淺色版截圖（`--theme light`），紅色車 T02／T06／T11 shot01，自動遮罩 |

## 錄影內容（全部是 GUI 實際執行的畫面，沒有模擬進度）

1. 資料集紅色車 1.7 m → 自動遮罩（YOLO11 → SAM）→ 6 種方法同時估測（CA-DFDS 1.43 m）
2. 換距離 3.7 m（CA-DFDS 3.53 m）→ 6.2 m（5.59 m）
3. 遮罩改用資料集手繪遮罩；深度模型切換「原始輸出／線性校正」
4. 影片模式：CARLA 連續接近 S1（`scripts/gen_continuous.py`，6.7 → 1.2 m，300 格），每 15 格自動遮罩＋估測（20 次），畫面顯示該格的真實距離（`--video-gt` 讀 `frames.csv`）

影片模式的輸入是 S1 的 PNG 以**無損** H.264 RGB（`libx264rgb -qp 0 -g 1`）封裝的 MP4，已逐格驗證與 PNG 完全相同（最大差 0），所以壓縮不會改變清晰度。這一段的遮罩是 YOLO → SAM 自動遮罩，數字和 `C-J1_continuous/S1_approach/per_frame.csv`（CARLA 實例分割遮罩）不同是正常的。

## 注意

- GUI 中 CA-DFDS 是 **CPU** 版（colour-science），一張 0.6–2.8 s；GPU 版每幀約 34 ms 見 C-J1 影片角落與 `C-M1_timing/`。
- 錄影只擷取 GUI 視窗本身（Win32 PrintWindow，`grab_window`），不會拍到桌面、檔案總管或其他視窗。
- 模型載入（暖機）期間不錄。

## 產生指令

```bash
logs/bin/ffmpeg.exe -framerate 30 -i <DATA>/continuous/S1_approach/R/f%04d.png -c:v libx264rgb -qp 0 -g 1 -preset ultrafast logs/scratch/S1_approach_lossless.mp4
.venv-cadfds/Scripts/python.exe gui_new_v3.py --theme light --demo-record results/demo/C-G1_gui/gui_v3_walkthrough.mp4 \
    --demo-video logs/scratch/S1_approach_lossless.mp4 --video-gt <DATA>/continuous/S1_approach/frames.csv
# 淺色截圖
.venv-cadfds/Scripts/python.exe gui_new_v3.py --theme light --mode auto --image <DATA>/firetruck_red/Test_dataset_Focus1500cm_f1.4_f22.0/T06/R/D3.7_shot01.png --screenshot results/gui_v3_light_mid_3.7m.png
```
