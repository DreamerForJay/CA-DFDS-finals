# 變更紀錄（CHANGELOG）

## 2026-12-12｜issue #18 GPU 計時口徑統一

執行者：Claude（實驗室主機，/loop）

- 新增 `scripts/timing_reconcile.py`（呼叫補充 M、AB 原程式，AG 照原迴圈重做，同 30 張）與 `results/timing_reconcile.json`。RESULTS 補充 AH。
- 71／75.1／79.8 ms 的差異來自：是否含遮罩載入（4.3 ms）、平均或中位數（約 3 ms）、裁切本身的成本（13 ms），以及每次執行約 ±3 ms 的變異。建議簡報統一寫「約 75 ms（約 13 FPS），含讀圖、不含遮罩產生」。

## 2026-12-12｜issue #17 混合系統條件執行計時

執行者：Claude（實驗室主機，/loop）

- 新增 `scripts/hybrid_timing.py`，以及 `results/hybrid_timing.csv`、`hybrid_timing_summary.json`、`fig_17_hybrid_timing.png`。RESULTS 補充 AG。
- 實測結果（含讀圖、不含遮罩，RTX 5080）：
  - CA-DFDS 單獨：75.1 ms
  - A 條件執行：84.8 ms（UniDepthV2 呼叫比例 39%，RMSE 0.217 m）
  - B 條件執行：96.5 ms（79%，RMSE 0.181 m）
  - 每張都跑兩模型：102.4 ms

## 2026-12-12｜issue #9 gamma 1.0 實際重新渲染

執行者：Claude（實驗室主機，/loop）

- `scripts/gen_multivehicle.py` 新增 `--gamma`。新渲染消防車 gamma 1.0 與預設值兩組（校正 3 色＋測試 4 色，精確遮罩），新增 `scripts/gamma10_eval.py`、`results/gamma10_render*.csv/json`。RESULTS 補充 AF。
- CARLA 0.10 相機預設 gamma 為 1.2（不是 2.2）。實際渲染下 CA-DFDS 仍略優於灰階（0.399 vs 0.422；gamma 1.0 時 0.422 vs 0.431），補充 O 的結論沒有重現。只用 J 一直最好。
- 線性管線（不解碼）會讓 CA-DFDS 惡化到 0.799 m，不建議。

## 2026-12-12｜issue #16 對焦 7 m vs 15 m 實測清晰度曲線

執行者：Claude（實驗室主機，/loop）

- `scripts/gen_multivehicle.py` 新增 `--focus` 參數（預設 1500 cm 不變），新渲染白色消防車在對焦 7 m／15 m 下 1–13 m 的影像。
- 新增 `scripts/focus_sigma.py`，以及 `results/focus_sigma.csv`、`focus_sigma_summary.json`、`fig_16_*.png`。RESULTS 補充 AE。
- 結果：對焦 7 m 時 6 m 與 11 m 的 σ 幾乎相同（散焦歧義）；對焦 15 m 時 1–13 m 嚴格單調。

## 2026-12-12｜issue #12 連續動態影片（鳥瞰／相機視角／旋轉）

執行者：Claude（實驗室主機，/loop）

- 新增 `scripts/vid12.py`，以及 `results/vid_12_*.mp4`（5 支）、`vid_12_*.csv`、`vid_12_summary.json`。RESULTS 補充 AD。
- 逐幀全自動遮罩的 CA-DFDS RMSE：紅 0.377、綠 0.367、藍 0.309 m。
- 旋轉後同一遮罩時誤差完全不變；重新自動分割時 0.631 m（YOLO 認不出倒立的車）。UniDepthV2 旋轉後 0.335 → 3.852 m。

## 2026-12-12｜issue #8 成本與市場比較

執行者：Claude（實驗室主機，/loop）

- 新增 `docs/MARKET_COMPARISON.md`：相機、雙目、2D／3D 光達、超音波、AGV 安全掃描器的價格與規格。共 10 個來源，查詢日期 2026-12-12；查不到的填「—」。RESULTS 補充 AC。

## 2026-12-12｜issue #5 低階硬體計時與加速

執行者：Claude（實驗室主機，/loop）

- 新增 `scripts/timing_platforms.py`（可在其他電腦獨立執行）與 `results/timing_platforms.json`。RESULTS 補充 AB。
- 256³ CIECAM02 查表與精確版完全相同；只用 CPU 4 執行緒時為 49.5 ms／張（約 20 FPS，相機串流情境）。縮成 1024×768 會讓 RMSE 由 0.337 變為 0.436 m，不建議。筆電與 Jetson 未量測。

## 2026-12-12｜issue #4 依車種自動選擇校正曲線

執行者：Claude（實驗室主機，/loop）

- 新增 `scripts/vehicle_select_prep.py`、`scripts/vehicle_select.py`，以及 `results/vehicle_select*.csv/json`、`vehicle_yolo_classes.csv`、`features/texture_f22_firetruck_*.npz`。RESULTS 補充 AA。
- 結果：車種已在曲線庫時，YOLO 類別選曲線平均 0.510 m（合併 0.589、人工指定 0.312 m）。未見過的車種時，沒有方法勝過合併曲線（0.731 m）。σ÷紋理不建議。

## 2026-12-12｜issue #15 白底推論流程圖

執行者：Claude（實驗室主機，/loop）

- 新增 `scripts/fig_pipeline_3dist.py`，以及 `results/fig_15_pipeline_3dist.png`、`fig_15_curve_with_samples.png`、`fig_15_summary.json`。RESULTS 補充 Z。
- 數字與 C-C1 `steps.json` 一致。

## 2026-12-12｜issue #14 灰階 vs CIECAM02 對照圖

執行者：Claude（實驗室主機，/loop）

- 新增 `scripts/fig_gray_vs_ciecam.py`，以及 `results/fig_14_*.png`、`fig_14_summary.json`。RESULTS 補充 Y。
- 結果：黑色車 1.7 m 灰階誤差 −0.25 → CA-DFDS −0.01 m；藍／黑色車整體改善，但紅／綠色車灰階較好，已如實呈現。

## 2026-12-12｜issue #13 有無分割遮罩對照

執行者：Claude（實驗室主機，/loop）

- 新增 `scripts/ablation_mask.py`，以及 `results/ablation_mask*.csv/json`、`fig_13_mask_region.png`、`fig_13_mask_rmse.png`。RESULTS 補充 X。
- 限定車輛區域讓近距離（≤ 3.7 m）RMSE 由 0.443 降到 0.22 m。外框與精細遮罩在這組 CARLA 資料幾乎相同（0.329／0.337 m）。

## 2026-12-12｜issue #3 曝光正規化

執行者：Claude（實驗室主機，/loop）

- 新增 `scripts/exposure_norm.py`，以及 `results/exposure_norm.{csv,png}`、`exposure_norm_summary.json`。RESULTS 補充 W。
- 共比較 10 種方法（N0–N5 與組合）。建議「已知曝光值反算＋排除飽和像素」（N5＋N3）：原始曝光 0.369 m（原 0.384），×0.5–×2.0 為 0.37–0.50 m（原 0.49–0.92）。用影像統計量正規化（σ ÷ 亮度、中位亮度、背景增益）會破壞跨車色校正，不建議。

## 2026-12-12｜issue #2 近遠互補（混合系統）

執行者：Claude（實驗室主機，/loop）

- 新增 `scripts/hybrid_eval.py`，以及 `results/hybrid.{csv,png}`、`hybrid_summary.json`。RESULTS 補充 V。
- 參數只用校正集決定。線性加權混合的 480 張 RMSE 為 0.181 m（CA-DFDS 0.337、UniDepthV2 0.357），但旋轉 180° 後升到 2.36 m（失去旋轉不變性）。

## 2026-12-12｜issue #1 校正成本曲線

執行者：Claude（實驗室主機，/loop 自動處理 lab-task）

- 新增 `scripts/calib_budget.py`（只用現有特徵），以及 `results/calib_budget.{csv,png}`、`calib_budget_summary.json`。RESULTS 補充 U。
- 結論：3 色 × 13 距離 × 1 張 = 39 張即可維持 0.337 m（與全部 390 張相同）。車色數與距離數影響大，每距離張數影響小（模擬上限）。

## 2026-12-12｜補齊 Demo 素材：CARLA 連續序列、GUI 錄影、網頁補充（遮罩盤點、通道權重互動、短片）

執行者：Claude（實驗室主機）

- **CARLA 連續序列（C-J1／C-L1／C-B1 ②③／C-M1）**：新增 `scripts/gen_continuous.py`，以和資料集相同的相機重新渲染 S1 接近、S2 往返、S3 四色、S4 停車場、S5 AGV 低視角（30 fps，共 1680 幀，含實例分割遮罩與側面／俯視觀察相機）。`scripts/eval_continuous.py` 逐幀算四方法，沿用既有校正曲線。`scripts/make_continuous_assets.py` 產生三聯畫面、1×4 比較、逐幀誤差曲線、片尾 RMSE 卡、角落 GPU 計時和 `camera_views.mp4`。結果見 RESULTS 補充 T：≤ 3.7 m 時 CA-DFDS 最準；S5 因相機高度與校正不同而失敗，如實列出。
- **GUI（C-G1、issue #7）**：`gui_new_v3.py` 新增 `--theme light`、`--video-gt`、`--demo-record`（自動操作並只擷取 GUI 視窗錄影）。產出 `results/demo/C-G1_gui/gui_v3_walkthrough.mp4`（57.6 s）和 `results/gui_v3_light_*.png`。
- **網頁補充（CA-DFDS repo `gradio_demo/LAB_CAPTURE_REQUEST.md`）**：新增 `scripts/export_web_supplement.py`、`scripts/make_web_clips.py`，輸出到 `CA-DFDS/docs/web_demo_supplement/`：
  - 48 個樣本的手繪遮罩盤點與匯出，48／48 配對成功。
  - CIECAM02 通道權重互動頁：用 3×3 共變異矩陣精確計算 σ(w)，以原權重重現差 0。
  - 3 段 720p 短片：操作、架設、使用。
- `scripts/export_web_assets.py`：
  - 加入 C-G1、C-J1、C-L1、`camera_views_short.mp4`。
  - 改為只替換自己列出的資料夾，避免刪掉網頁 repo 中他人新增的 `assets/demo/scenario_replays/`。
- 網頁 repo 本機原有未提交的舊草稿（`docs/index.html`、`docs/demo/`，與 GitHub 上較新的版本不同）已用 `git stash` 保存（`lab-host local drafts before pulling 2026-12-12`），沒有刪除。
- 文件：`docs/DEMO_ASSETS.md` 狀態、`results/demo/README.md`、`RESULTS.md` 補充 T、`AGENTS.md`。

## 2026-11-18｜本機研究專案頁改版

執行者：Codex

- 依作品說明書重整 `web_demo/index.html`、`style.css` 和 `demo.js`，以研究動機、三項技術貢獻、完整系統架構與基準評測組織內容。說明 SAM 2、YOLO11m → SAM ViT-B 與式 (5)／(7) 的適用範圍。
- `web_demo.py` 提供本機作品說明書 PDF 與 48 個樣本的遮罩外接框。圖檔放在 `web_demo/figures/`，`scripts/make_web_replays.py` 可重建外接框資料。
- Teaser 採整欄寬度。可見的指定影片和同步比較會自動播放，手動選擇距離時停止同步換幀，支援系統的減少動態設定。
- 更新網頁操作影片，驗證 1440 px 桌面、390 px 手機、PDF Range、48 框座標、遮罩與誤差圖、滑桿及本機 CPU 重跑。


## 2026-11-18 · GitHub Pages 互動 Demo 與情境素材

- [互動 Demo](https://dreamerforjay.github.io/CA-DFDS/demo/) 使用既有 C-E1 逐幀 CSV 和 RMSE 摘要，加入可點擊的影片誤差曲線。
- [情境重播素材](https://drive.google.com/file/d/1vTQBF6ip9IP5NBCEDEwuGuHkvaHctTx7/view) 含三段 CARLA 離散樣本回放、逐幀 CSV 和本機網頁操作錄影。可用 `scripts/make_web_replays.py` 重建三段回放。

每次有更動請在**最上方**新增一筆：日期、執行者、做了什麼、影響的檔案、結果。規則見 [AGENTS.md](../AGENTS.md)。

---

## 2026-11-18｜CA-DFDS 本機互動研究展示

執行者：Codex

- `run_gui_new.bat` 預設開啟 http://127.0.0.1:8765/，具參數的既有桌面操作及 `--desktop` 仍可使用。
- `web_demo.py` 與 `web_demo/` 提供本機展示、四車色同步比較、逐步推論、拖曳對照、排行榜、誤差分析、失敗案例及效能表。可使用資料集遮罩現算四個 DFD 變體。
- `scripts/make_web_replays.py` 用本機 CARLA 原圖與逐幀估測輸出接近、往返與四車色三段 H.264 影片及 CSV，輸出到 `results/demo/scenario_replays/`。三段影片為離散影像回放。另錄製 18 秒網頁操作，包含 CUDA 測距與拖曳對照。
- 測試四車色的 CPU 路徑與 CUDA FP32 路徑，驗證影片的 HTTP Range 跳轉。量測條件沿用既有評測，網頁顯示的即時數值是單張試跑耗時。
- 側面與俯視提供拍攝示意，停車場入庫及倉儲 AGV 保留為待驗證的應用情境。

---

## 2026-11-18｜Demo 素材（DEMO_ASSETS P0＋P1）與網頁素材

執行者：Claude Code（實驗室 RTX 5080 主機），依 repo 擁有者新增的 `docs/DEMO_ASSETS.md`

- **新增 STMAP 基準**（Subbarao & Surya 1994，兩張影像 f/1.4＋f/22）：`scripts/stmap_eval.py`，公式同學長 `stmap_dfds_rotation_eval.py`；校正協定與其他方法相同（白＋灰＋黑、二次）。
  - `build_calibrations.py` 新增 `stmap`；`compare_methods.py` 手繪遮罩表新增 STMAP 一列；`results/timing.json` 新增 `stmap`（139 ms／張，CPU）。原有數字未變。
  - 480 張 RMSE 0.478 m（RESULTS 補充 S）。
- **旋轉 180° 實驗**：`baselines/demo_deep.py`（UniDepth／Depth Pro 對 480 張旋轉影像推論＋demo 用深度圖），CA-DFDS 重新計算旋轉後特徵。
  - CA-DFDS 0.337 → 0.337 m；STMAP 0.478 → 0.785；UniDepth（線性校正）0.357 → 3.013；Depth Pro（線性校正）0.751 → 1.524（RESULTS 補充 S）。
  - `deep_worker.depth()` 新增 `return_map` 參數（預設關閉，GUI 行為不變）。
- **素材產生器** `scripts/make_demo_assets.py` → `results/demo/<代號>/`（影片 1080p H.264、精華版、首幀、關鍵影格、per_frame.csv、summary.json、README.md）：
  - C-A1 Teaser 三聯畫面；C-C1 輸入→輸出 7 步 × 近／中／遠；C-E1 四方法 1×4 同步比較＋逐幀誤差曲線＋片尾 RMSE 卡；C-F1 旋轉 180° 與灰階 vs CIECAM02 拖曳對照；
  - C-B1 相機配置示意圖；C-D1 散焦理論曲線＋動畫＋f/1.4 vs f/22 成對圖；C-H1 排行榜；C-I1 分析圖＋`charts.json`；C-M1 計時圖；C-K1 失敗案例說明。
  - 總表：`results/demo/README.md`。所有數字出自 `results/` 的結果檔；影片裡的 12 個距離是資料集分別拍攝的影像，已在畫面與 README 註明非連續拍攝。
- **網頁素材**：`scripts/export_web_assets.py` 把壓縮版（JPG、影片、資料檔、`manifest.json`，共約 46 MB）輸出到網頁 repo `DreamerForJay/CA-DFDS` 的 `docs/assets/demo/`，並推上 GitHub（未改 `index.html`）。
- 文件：DEMO_ASSETS 狀態欄、NEXT_EXPERIMENTS V1／V4／V5／V7／V9、RESULTS 補充 S、ARCHITECTURE 4.1／4.3、MATERIALS_NEEDED（CIECAM02 GPU 時間、散焦參數、自動遮罩時間已有數字）、AGENTS。
- 尚未完成：C-B1 CARLA 第三人稱影片、C-J1／C-L1 連續情境（需開 CARLA 渲染）、C-G1 GUI 錄影、C-R1 實拍。

---

## 2026-11-16｜M7 數據報告（投影片格式）

執行者：Claude Code（實驗室 RTX 5080 主機），應 repo 擁有者要求

- 新增 `scripts/m7_report.py`，依週會投影片格式產生 M7 圖表，存放於 `results/m7_report/`：
  - 各車種、各色的測試結果表（原始距離／預測距離／差距／誤差百分比／RMSE）。
  - 各車種白／黑／灰校正曲線。
  - 3.7 m 前後平均誤差長條圖。
  - 校正方式比較圖。
  - `tables.json`。
- 新增報告 `docs/M7_MULTIVEHICLE_REPORT.md`（圖表與 Markdown 表格）；RESULTS 補充 R 加上連結。
- 另做成投影片（17 頁）：https://claude.ai/artifact/FweFXJij7ewE1wwwLnEUXR（連結已寫入報告開頭）。

---

## 2026-11-16｜M7：用 CARLA 重新產生多車種資料

執行者：Claude Code（實驗室 RTX 5080 主機）

- 新增 `scripts/gen_multivehicle.py`：
  - 拍攝設定同 `get_dataset2.py`，但明確指定車種、不 fallback。
  - 加入 instance segmentation 相機，自動產生遮罩。
- 新增 `scripts/run_multivehicle.sh`：
  - 產生轎車 charger、SUV patrol、貨車 ambulance，各 3 個測試色（紅／藍／黑）與 3 個校正色（白／灰／黑）。
  - 另產生 carlacola 原廠塗裝的測試集。
  - 共 19 組，約 75 分鐘，存放於 `<DATA>/multivehicle/`（不進 git、不進 Drive）。
- 新增 `scripts/m7_multivehicle_eval.py`：以 4 種校正方式評估。
- 結果見 RESULTS 補充 R：
  - 消防車校正套到其他車：RMSE 0.5–1.6 m（高估）。
  - 自己車種校正：0.17–0.47 m。
  - 留一車種：0.50–1.13 m。
  - 結論：校正依車種而定，跨車種需要紋理正規化。
- 檔案：
  - `results/multi_vehicle_carla*.{csv,jpg}`、`features/mv_*.npz`
  - `logs/multivehicle_gen.log`、`logs/m7_eval.log`
  - RESULTS、NEXT_EXPERIMENTS（M7 ✅）、IMPROVEMENT_PLAN（A7）、AGENTS

---

## 2026-11-16｜重建 repo、issue 改為文件

執行者：Claude Code（實驗室 RTX 5080 主機），應 repo 擁有者要求

- 原因：
  - 11-15 改寫前的 8 個舊 commit 仍以未參照物件留在 GitHub。
  - 因此 repo 首頁側欄的 Contributors 一直顯示他人帳號。
- 處理：
  1. 關閉已完成的 issue #1、#3、#4、#5、#6。
  2. 把 8 個 issue 的內容與留言匯出到 [ISSUES_ARCHIVE.md](ISSUES_ARCHIVE.md)。
  3. 備份到 `D:\Carla-0.10.0-Win64-Shipping\backup_CA-DFDS-finals_20261116\`（git mirror＋issues.json）。
  4. 舊 repo 改名為 CA-DFDS-finals-old；以原名建立新 repo，推送完整 main 歷史（commit、作者、時間不變）。
  5. 確認無誤後刪除舊 repo。
- repo 網址不變：<https://github.com/DreamerForJay/CA-DFDS-finals>
- 之後不再開 issue：待辦寫在 NEXT_EXPERIMENTS.md，結果寫在 RESULTS.md（AGENTS 第 2 節第 4 點）。
- 原 issue 連結（`.../issues/N`）已失效，請改看 ISSUES_ARCHIVE.md。

## 2026-11-16｜GitHub issue #1–#8 實驗

執行者：Claude Code（實驗室 RTX 5080 主機），應 repo 擁有者要求依 issue 執行。結果見 RESULTS「2026-11-16 GitHub issue 實驗」（補充 K–Q）。

- **#1（M3）完整管線計時**
  - 新增 `cadfds_gpu.py`：PyTorch 版 CIECAM02、拉普拉斯、共變異；與 CPU 特徵相對誤差 1.8e-13。
  - CIECAM02 轉換 2283 → 17.8 ms（fp64）；整條管線 10.8–14.1 FPS；含 YOLO＋SAM 約 5 FPS。
  - 檔案：`results/timing_full_pipeline.json`、`scripts/m3_timing_full_pipeline.py`
- **#2 前期研究硬體**：論文、簡報、中文初稿都沒有記載，需向作者詢問。
- **#3（M1）式 (5)／(7) 對照**：互有勝負，建議統一寫式 (5)。檔案：`results/eq5_vs_eq7.csv`、`scripts/m1_eq5_vs_eq7.py`
- **#4（M2）消融 E**
  - 6 色校正，權重 (0.9786, 0.0214, 0)；14 個未參與校正車色 0.303 m，與 J only 0.301 m 相當。
  - 檔案：`results/ablation_E*.{csv,json}`、`scripts/m2_ablation_E.py`
- **#5（M4）全自動遮罩**
  - 校正集也改用自動遮罩（IoU 0.892），全自動 CA-DFDS 0.317 m。
  - 檔案：`results/auto_mask.csv`、`results/auto_mask_summary.json`、`results/auto_mask_examples/`、`features/cal_auto_*.npz`、`scripts/m4_auto_mask_{calib,report}.py`
- **#6（M5）gamma**
  - 現有資料沒有 gamma 混用（log-log 斜率 0.84–1.06）。
  - 全部轉為線性光後，灰階 0.332 → 0.251、CA-DFDS 0.337 → 0.276 m，需以 CARLA 重渲染確認。
  - 檔案：`results/gamma_check.csv`、`results/19colors_gamma_unified.csv`、`features/g1_*.npz`、`scripts/m5_gamma.py`
- **#8（M7、M8）其他車種與失敗案例**
  - `datas/audi.etron` 與 `datas/ford.mustang` 其實是同一台 SUV（nissan.patrol_2021）。
  - 套用消防車校正 RMSE 1.27 m（高估約 1.1 m）。
  - 7.2 m 為 0.48 m；翻轉不變；曝光 ±30% 時 0.41–0.62 m；紋理與誤差 ρ = −0.44。
  - 檔案：`results/multi_vehicle.csv`、`results/failure_cases/`、`scripts/m78_vehicle_failure.py`、`logs/m78.log`
- **#7 實體相機**：本機無法執行。
- 文件：更新 RESULTS、NEXT_EXPERIMENTS（M1–M5、M8 ✅，M7 🔄）、IMPROVEMENT_PLAN（A3、C2 ✅，A7 🔄）、AGENTS。
- 已用 gh（DreamerForJay 登入，安裝於 `C:\Program Files\GitHub CLI`）在 issue #1–#8 各貼一則結果摘要留言；#1、#3、#4、#5、#6 可關閉，#2、#7、#8 保持開啟。
- GitHub Contributors：main 上所有 commit 都已是 DreamerForJay。但改寫前的 8 個舊 commit 仍以未參照物件留在 GitHub，因此頁面側欄的 Contributors 快取仍可能顯示他人帳號；需 repo 擁有者聯絡 GitHub Support 清除。

## 2026-11-16｜GUI 改名：學長舊版 與 新版 v3

執行者：Claude Code（實驗室 RTX 5080 主機），應 repo 擁有者要求

| 原名 | 新名 | 說明 |
|---|---|---|
| `gui_demo.py`（v3） | `gui_new_v3.py` | **新版 v3**，視窗標題與頁首加上「新版 v3」 |
| `run_gui.bat` | `run_gui_new.bat` | 啟動新版 |
| （commit 782066e 的初版 `gui_demo.py`） | `gui_old_senior.py` ＋ 新增 `run_gui_old_senior.bat` | **學長舊版**（論文權重、單一方法），從 git 歷史還原 |
| `results/gui_1–3.png` | `results/gui_old_senior_1–3.png` | 舊版截圖 |
| `results/gui_v3_*.png` | `results/gui_new_v3_*.png` | 新版截圖 |

- 學長舊版只改了視窗標題，並讓校正檔路徑以程式所在資料夾為準，運算邏輯不變。
- 已同步更新 README、AGENTS、RESULTS（任務 G、補充 I）、GUI_DEMO、ARCHITECTURE、IMPROVEMENT_PLAN、LAB_REPORT_2026-11-15、`logs/gui_screenshots.py`、`baselines/deep_worker.py` 中的檔名。
- 本 CHANGELOG 較早的條目保留當時的檔名，不回頭修改。

## 2026-11-16｜深度模型線性校正、全自動遮罩（YOLO → SAM）、GUI v3

執行者：Claude Code（實驗室 RTX 5080 主機），應 repo 擁有者要求

- **深度模型線性校正（公平比較）**：
  - 新增 `results/deep_calib.csv`：在 CA-DFDS 校正集上跑 UniDepth、Depth Pro，共 390 張。
  - `scripts/build_calibrations.py` 擬合 `unidepth_lin`、`depthpro_lin`。
  - 結果：UniDepth 1.879 → **0.357 m**，Depth Pro 0.871 → 0.751 m。CA-DFDS 為 0.337 m。
- **全自動遮罩**：
  - torch 環境安裝 `ultralytics` 8.4.214，權重放在 `models/yolo11m.pt`。只新增套件，沒有更動 torch、numpy、OpenCV 等原有套件。
  - `deep_worker.py` 新增 `detect`、`auto`：YOLO → SAM，影片追蹤，近距離後備。
  - `eval_deep.py` 新增 `--set calib` 和 `--auto`；新增 `scripts/eval_auto_mask.py`。
  - 結果：IoU 0.906；CA-DFDS 在全自動遮罩下 RMSE 0.310 m。
- **GUI v3**（`gui_demo.py`）：
  - 重新排版：頁首（含硬體狀態）、左欄步驟卡片、中間影像、右欄結果卡片。
  - 可調整框：拖角點和邊調大小、拖框內移動、滾輪縮放，SAM 即時重新分割。
  - 遮罩新增「自動偵測」；輸入新增影片模式（播放，每 N 格處理一次）。
  - 只有主方法有完整說明，其他方法以滑鼠提示呈現。
  - 深度模型可切換原始輸出或線性校正。
  - 分項計時以兩欄顯示。
- 新增 `scripts/make_test_video.py`（測試影片）；`compare_methods.py` 改為同時輸出手繪和自動遮罩兩組結果。
- 文件：
  - ARCHITECTURE.md 改寫：遮罩來源、三個 CA-DFDS 版本的差別、全自動流程、公平比較與各距離分析。
  - 更新 GUI_DEMO.md（v3）、RESULTS 補充 J、AGENTS（報告口徑）、NEXT_EXPERIMENTS（M4 ✅）、IMPROVEMENT_PLAN（C3、C8 ✅，新增 C9）。
- 截圖：`results/gui_v3_1`–`5`，v2 截圖已刪除。

## 2026-11-16｜GUI v2（方法比較）、UniDepth／Depth Pro／SAM 比較、架構說明

執行者：Claude Code（實驗室 RTX 5080 主機），應 repo 擁有者要求

- **GUI v2**（`gui_demo.py`，`run_gui.bat` 同步更新）：
  - 修正字被裁切：支援高 DPI、右側面板自動換行、視窗可縮放。
  - 選影像：資料集瀏覽器（車色選單、距離滑桿、張數、←→↑↓ 快捷鍵），可拖放檔案。
  - 遮罩：自動載入對應的手繪遮罩；「指定遮罩檔…」直接開在遮罩資料夾。
  - 遮罩模式三選一：資料集遮罩、SAM 框選（GPU）、手動塗抹，並顯示和手繪遮罩的 IoU。
  - **6 種方法同時比較**：CA-DFDS 三種權重、灰階 DFD、UniDepth V2、ML-Depth-Pro。
    - 配色區分：暖色是本研究、冷色是他人方法、灰色是傳統基準。
    - 結果表、距離數線、影像標籤即時更新，★ 標示本張最佳。
  - 自動偵測 CPU、GPU（型號、VRAM、CUDA），即時顯示計時。
  - 截圖改用 PrintWindow，只擷取 GUI 視窗；之前的全螢幕擷取會拍到其他視窗，例如遠端軟體通知。
- **新增 `baselines/`**：
  - `deep_worker.py`：在 torch 環境以子程序執行 SAM、UniDepth、Depth Pro。
  - `eval_deep.py`：批次評估。
- **新增 `scripts/`**：`build_calibrations.py`（各方法的校正曲線）、`compare_methods.py`（整體比較表）。
- `cadfds_core.py` 新增 `crop_to_mask`：只算遮罩外框範圍，結果與整張相同（已驗證差異為 0），遠距離由 2.3 s 降到 0.6 s。原有函式未變。
- **新結果**（RESULTS 補充 H、I）：
  - 480 張整體 RMSE：CA-DFDS 0.337、重新最佳化 0.314、J only 0.313、灰階 0.362、Depth Pro 0.871、UniDepth 1.879 m。
  - SAM 框選與手繪遮罩的 IoU 平均 0.945。
  - 新檔案：`results/method_comparison.*`、`deep_baselines.csv`、`calibration_methods.json`、`gui_v2_*.png`。
- **新增 [docs/ARCHITECTURE.md](ARCHITECTURE.md)**：整體流程、遮罩說明（目前用手繪遮罩，SAM 和 YOLO 的差異）、方法比較與公平性說明、硬體。
- NEXT_EXPERIMENTS.md：M3、M4 改為 🔄 並註明已量測與尚缺項目；新增「與單張深度模型比較」✅。
- 更新：GUI_DEMO.md（v2 操作）、AGENTS.md、README、IMPROVEMENT_PLAN（C3 🔄、C6、新增 C7 ✅、C8 ⬜）、`logs/gui_screenshots.py`（改呼叫 `--screenshot`）。

## 2026-11-15｜GUI demo 啟動方式與進度紀錄

執行者：Claude Code（實驗室 RTX 5080 主機），應 repo 擁有者要求

- 新增 `run_gui.bat`：點兩下即可用 `.venv-cadfds` 啟動 `gui_demo.py`，並自動載入 `results/calibration_opt.json`。
- 新增 [docs/GUI_DEMO.md](GUI_DEMO.md)：啟動方式、操作步驟、範例影像與遮罩路徑、在別台電腦執行的方法。
- 更新 `AGENTS.md`：第 1 節加入目前進度與下一步候選，第 5 節加入 GUI 指令；README 加入 GUI 說明連結。
- 程式與數值結果皆未變更。

## 2026-11-15｜上傳 Google Drive、修正 commit 作者、建立協作說明

執行者：Claude Code（實驗室 RTX 5080 主機），應 repo 擁有者要求

1. **修正 commit 作者**
   - 問題：實驗室主機的全域 Git 身分屬於他人，GitHub 將 2026-11-15 的 8 個 `lab results` commit 顯示為 `wiwihuang-cs` 所提交。
   - 處理：以 `git filter-branch --env-filter` 只改寫這 8 個 commit 的作者／提交者為 `DreamerForJay <DreamerForJay@users.noreply.github.com>`（內容、訊息、時間不變；改寫前後檔案樹已比對相同），並 `push --force-with-lease`。
   - 預防：在本 repo 設定 `git config --local user.name/user.email` 為 DreamerForJay；全域設定未更動。
   - 新舊 commit 對照：`1aeabbb→4e8948c`、`338546b→d27caa2`、`d1fe493→520c278`、`82487cf→4c0645a`、`743cd66→a4051a3`、`a211975→e34bb8f`、`279aa8e→65b1bbf`、`bbe0f65→98a297f`。
2. **上傳 Google Drive**（<https://drive.google.com/drive/folders/1L9zNHvzAKqQlTgFMuWbNuePYAKy4IThV>）
   - 工具：rclone v1.76.0（官方免安裝版，已驗證 SHA256），放在 `D:\Carla-0.10.0-Win64-Shipping\tools\rclone\`；remote `cadfds_gdrive` 以 `root_folder_id` 限定只能操作上述資料夾，由使用者於瀏覽器授權。
   - 上傳：`CA-DFDS-finals/`（repo 鏡像，不含 `.git`、`.venv-cadfds`、`logs/bin`、`logs/scratch`）與 `cadfds_results_20261115.zip`（成果壓縮檔）。
     - `CA-DFDS-finals/`：<https://drive.google.com/drive/folders/1dhRViJVTi19B6Qj7G2V88P_CmXReAIpD>（71 個檔案，`rclone check` 0 差異）
     - `cadfds_results_20261115.zip`（7.3 MB）：<https://drive.google.com/file/d/1yFIqqWjWMSxpD6vyn_aymB_9c4OBez7Q/view>
     - 內容：`results/`、`features/`、`logs/*.log|*.sh|*.py`、`RESULTS.md`、`AGENTS.md`、`docs/`
     - 分享權限沿用 Drive 父資料夾設定，未另外開放。
     - 過程中遇到 rclone 共用 client_id 被限流（403 Quota exceeded），以限速重試解決。
   - 新增 `scripts/sync_drive.sh` 供之後同步使用。
3. **協作說明**：新增 [AGENTS.md](../AGENTS.md)（環境、資料位置、Git 身分、Drive 同步、協作規則）、`CLAUDE.md`（指向 AGENTS.md）與本 CHANGELOG；README 開頭加上指引。

## 2026-11-15｜README 任務 A–G 全部完成

執行者：Claude Code（實驗室 RTX 5080 主機）

- 任務 A：抽取 28 組特徵（校正 6 色、測試 22 色）→ `features/*.npz`
- 任務 B：表 8 於測試距離 1.2–6.7 m 重做、式 (5)／(7) 重新最佳化 → `results/table8_testdist.csv`、`results/reopt_eq*.json`、`results/calibration_opt.json`
- 任務 C：demo 影片 → `results/CA-DFDS_demo_testdist.mp4`
- 任務 D：處理時間 → `results/timing.json`
- 任務 E：22 色 × 6 種設定 → `results/19colors_opt.csv`
- 任務 F：學長原始程式 → `results/original_code/`
- 任務 G：GUI 截圖 → `results/gui_*.png`
- 文件：`RESULTS.md`、`docs/IMPROVEMENT_PLAN.md`、`docs/LAB_REPORT_2026-11-15.md`
- 重要發現：校正用黑色車影像已於 2026-07-31 重新產生，論文校正曲線無法以現有資料重現（詳見報告第 4 節）
