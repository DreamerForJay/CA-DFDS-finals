# S2 前車往返：1.2 → 6.7 → 1.2 m

連續 30 fps · 綠色消防車（未參與校正的車色）

| 檔案 | 內容 |
|---|---|
| `video.mp4` | 三聯畫面（輸入＋遮罩＋估測｜清晰度熱圖｜估測 vs 真實曲線）＋側面與俯視視角＋每幀計算時間（C-M1）；片尾數據卡 2 s |
| `video_short.mp4` | 簡報用精華版（加速 1.3 倍，≤ 16 s） |
| `compare.mp4` / `compare_short.mp4` | 1×4 同步比較：Depth Pro（2024）、UniDepthV2（2025）、STMAP（1994）、CA-DFDS（加框）；逐幀誤差曲線＋游標；片尾 RMSE 卡 |
| `poster.jpg`、`keyframes/` | 首幀與列印版 4 張關鍵影格 |
| `per_frame.csv` | 每幀：真實距離、四方法估測與誤差、σ、計算時間 |
| `summary.json`、`meta.json` | 整段數字、CARLA 設定 |

## 數字（480 幀，1.20–6.70 m）

| 方法 | RMSE (m) | ≤ 3.7 m | > 3.7 m |
|---|---|---|---|
| CA-DFDS（本作品） | 0.248 | 0.0993 | 0.3277 |
| UniDepthV2（2025） | 0.571 | 0.7452 | 0.3484 |
| STMAP（1994） | 0.592 | 0.7541 | 0.3942 |
| Depth Pro（2024） | 0.265 | 0.3143 | 0.2108 |

CA-DFDS 每幀計算時間中位數 35.85 ms（GPU 版 CIECAM02，NVIDIA GeForce RTX 5080，只算遮罩範圍的裁切，不含讀檔與遮罩）。

## 設定與限制

- CARLA 0.10 Town10HD 連續渲染 30 fps：與資料集相同的相機（40 mm、f/1.4＋f/22、對焦 15 m、2048×1536、相機高 0.8 m），目標車逐幀平移（kinematic），量測相機關閉動態模糊。
- 遮罩為 CARLA 實例分割（取畫面中央三分之一內像素最多的車），不是手繪也不是 YOLO／SAM。
- 四個方法的校正曲線都沿用 `results/calibration_methods.json`（白＋灰＋黑校正集，1.0–7.0 m），**沒有**針對本段重新校正。
- 與 480 張評測集是不同的資料，數字不要混在一起比較。

## 產生方式

```bash
../venv-carla/Scripts/python.exe scripts/gen_continuous.py S2          # CARLA server 需先啟動
HF_HUB_OFFLINE=1 ../.venv/Scripts/python.exe scripts/eval_continuous.py S2_roundtrip
../.venv/Scripts/python.exe scripts/make_continuous_assets.py S2_roundtrip
```
