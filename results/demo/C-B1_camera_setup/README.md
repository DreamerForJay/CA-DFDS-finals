# C-B1 拍攝角度／相機配置

- `camera_setup.png`：側視＋俯視示意圖（相機位置、視角、距離刻度、15 m 對焦平面）。依 `get_dataset2.py` 的參數繪製：40 mm 鏡頭、36 mm 感光元件（水平視角 48.5°）、
  2048×1536、相機高 0.8 m、f/1.4（R 資料夾）與 f/22（L 資料夾）兩台相機同位置、對焦 15 m、前車在相機正前方，距離為相機到前車車尾。
- `camera_views.png`：實際相機視角（紅色車 1.2／3.7／6.7 m）。
- **尚缺**：CARLA 第三人稱側面追蹤視角影片與俯視全景（需開 CARLA 伺服器重新渲染），尚未產出；目前以示意圖代替。
- 示意圖中車輛大小僅示意，不按比例。
- 產生：`python scripts/make_demo_assets.py --only C-B1`

## 2026-12-12 補充：CARLA 第三人稱影片（DEMO_ASSETS C-B1 ②③）

- `camera_views.mp4`（12 s，1080p）／`camera_views_short.mp4`／`camera_views.jpg`：同一時刻的三個畫面：
  ① 相機視角（量測用影像）
  ② 側面第三人稱：地面標出距相機 1–7 m 的刻度，藍色箭頭為量測距離（相機 → 前車車尾）
  ③ 俯視全景：藍點為相機，藍線為目標車尾的真實位置
- 刻度依 `gen_continuous.py` 記錄的相機幾何（`meta.json` 的 `geometry`）以針孔模型投影到觀察相機畫面，不是手動擺放的。
- 來源：S1 連續序列（`<DATA>/continuous/S1_approach/side|top|R`），`scripts/make_continuous_assets.py` 的 `camera_views()`。
