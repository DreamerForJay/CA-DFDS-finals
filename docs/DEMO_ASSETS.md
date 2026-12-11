# CA-DFDS Demo 素材需求（網頁＋簡報，目前最優先）

> **目前最優先（2026-11-18）**：網頁（GitHub Pages）與簡報都會用到以下影片／圖表素材。請實驗室依 P0 → P1 → P2 順序產出，完成一項就更新本文件狀態欄並推上 GitHub。
> 原則：畫面上出現的每個數字都必須來自同一次推論的輸出檔（`results/`），附上產生腳本；結果不佳的情境如實呈現。未量測的項目不放上網頁與簡報。

## 一、參考專案頁的素材類型（2026-11-18 逐頁檢視）

| 專案頁 | 用到的素材與呈現方式 |
|---|---|
| MoGe-3（qft-333.github.io/moge3page） | Teaser 影片；結果畫廊（點縮圖切換場景）＋互動 3D 檢視器；方法步驟滑桿（Coarse → Refined 逐步）；**與其他方法比較時可切換方法**的 3D 檢視；零樣本定量比較表；重點結論（Takeaways） |
| Scal3R（linjohnss.github.io/scal3r） | 長序列「輸入影像／BEV／結果」三支影片**同步播放**；與基準方法並排；互動點雲檢視；魯棒性分析 |
| GaMO（yichuanh.github.io/GaMO） | 2×3 拼貼 Teaser；每個場景「基準 vs. Ours」**拖曳滑桿影片**，多場景可切換 |
| BRDFusion（shigon255.github.io/brdfusion-page） | 多場景 Teaser 輪播；**同一場景 4 欄同步影片**（3 個比較方法＋Ours）；應用情境格狀影片 |
| RL-AWB（ntuneillee.github.io/research/rl-awb） | 首頁輸入／輸出拖曳對照；逐步改善動畫；**逐方法切換比較**；結果表 |
| DF3DV-1K（johnnylu305.github.io/df3dv1k_web） | YouTube 介紹影片；**排行榜表格**（排名、方法、指標、論文／程式碼連結、發表年份與會議）；資料集展示影片 |
| JanusMesh（siang1105.github.io/JanusMesh.github.io） | Teaser；依類別分組的結果影片牆 |
| VCD Analysis（yilunlee.github.io/VCD_Analysis） | 定量結果表＋多張**分析圖**（分布、熵、行為統計）＋可視化範例 |

## 二、常見素材清單（本作品對應）

| 代號 | 素材類型 | 呈現方式（網頁／簡報） |
|---|---|---|
| A | Teaser 影片（≤ 20 s） | 網頁首屏自動靜音循環；簡報封面後或系統展示頁 |
| B | 拍攝角度／相機配置 | 相機位置示意圖＋第三人稱視角影片，讓評審知道「相機裝在哪、看到什麼」 |
| C | 實際輸入 → 輸出 | 原始影格 → 中間結果 → 最終輸出，同一張影像逐步顯示 |
| D | 方法步驟滑桿 | 拖曳滑桿看每一步的變化（參考 MoGe-3 Coarse→Refined） |
| E | 多方法同步比較影片 | 同一輸入、同一幀號，2×2 或 1×4 格狀；本作品格子加框標示 |
| F | 前後拖曳對照 | 補償前／後、原始／旋轉等成對畫面（參考 GaMO、RL-AWB） |
| G | 互動檢視 | GEMO3D：BEV／3D 框可切換方法；CA-DFDS：距離儀表＋清晰度熱圖切換 |
| H | 定量比較表（排行榜式） | 方法名附年份與會議、最佳值粗體、本作品列標色、可排序 |
| I | 分析圖表 | 誤差 vs. 距離／角度／車色、逐幀誤差曲線、魯棒性 |
| J | 結果牆 | 依情境分組的小影片格（跟車、超車、對向…） |
| K | 失敗案例 | 每例一張圖＋一句原因 |
| L | 應用情境影片 | 對應海報「應用」的實際畫面 |
| M | 即時性 | 畫面角落顯示 FPS／每幀處理時間（需與 timing 結果一致） |

## 三、Demo 比較與數據的呈現設計（網頁與簡報共用）

1. **同步格狀比較**：同一段序列，各方法一格（標題「方法名（年份）」），所有格子同一幀號；本作品格子用主題色細框。每格左下角疊加該幀誤差（例：中心誤差 0.21 m）。
2. **影片下方逐幀誤差曲線**：x 軸幀號、y 軸誤差，各方法一條線，游標隨影片移動；曲線資料由 `per_frame.csv` 產生，網頁可互動。
3. **片尾數據卡**：影片最後 2 秒顯示該段 RMSE／平均誤差（與 `results/` 一致），方法名附年份。
4. **前後拖曳對照**：成對 PNG 或影片，左右同尺寸、同裁切。
5. **簡報用法**：每支影片另輸出 10–15 秒精華版（1080p、循環）；**列印版**用同一段的 3–4 張關鍵影格橫排取代影片。
6. **網頁用法**：每個情境一個分頁（tab）；上方影片、下方曲線與數據卡；另放完整排行榜表。

## 四、交付格式（每項素材一個資料夾）

```
results/demo/<代號>/
  video.mp4        1920×1080、30 fps、H.264（-crf 23 -pix_fmt yuv420p），≤ 25 MB
  video_short.mp4  簡報用 10–15 s 精華版
  poster.jpg       首幀
  keyframes/       列印版用 3–4 張關鍵影格（PNG）
  per_frame.csv    幀號、GT、各方法預測與誤差（網頁畫曲線用）
  summary.json     該段的彙總數字（RMSE、平均誤差、幀數、距離範圍）
  README.md        資料來源、設定、權重、產生指令
```
大於 25 MB 的原始影片放雲端，連結寫入 `docs/MATERIALS_NEEDED.md`。

## 五、CA-DFDS 素材清單與優先順序

| 代號 | 優先 | 素材 | 內容與規格 | 比較／數據 | 狀態 |
|---|---|---|---|---|---|
| C-A1 | P0 | Teaser | 車輛由 6.7 m 接近至 1.2 m：輸入影像＋遮罩＋估測距離；≤ 20 s | 角落顯示 GT、估測、誤差 | ✅ 11/18 `results/demo/C-A1_teaser/`（三聯畫面 20 s＋精華 13 s） |
| C-B1 | P0 | 拍攝角度 | ①後對焦相機視角（f/1.4、對焦 15 m）②側面追蹤視角，地面標示 1–7 m 距離刻度 ③俯視全景 | 標註相機位置、對焦平面 15 m | ✅ 12/12 ①＋示意圖 11/18；②③ CARLA 側面第三人稱＋俯視影片 `C-B1_camera_setup/camera_views.mp4`（地面 1–7 m 刻度、標出測距端點＝車尾） |
| C-C1 | P0 | 輸入→輸出 | 近／中／遠 3 張：原圖 → SAM 2 遮罩 → J／a_c／b_c → 拉普拉斯清晰度熱圖 → σ → 距離 | 每步數值（JSON） | ✅ 11/18 `C-C1_input_output/`（7 步 × 3 距離；遮罩用資料集手繪，非 SAM 2） |
| C-E1 | P0 | 方法同步比較 | 同序列 1×4：Depth Pro（2024）、UniDepthV2（2025）、STMAP（1994）、CA-DFDS；各格顯示估測距離 | 逐幀誤差曲線；片尾 RMSE 卡（與 `method_comparison.md` 一致） | ✅ 11/18 `C-E1_method_compare/`（STMAP 新實作，480 張 RMSE 0.478 m） |
| C-F1 | P0 | 前後對照 | ①原始 vs. 旋轉 180°（各方法結果變化）②灰階清晰度 vs. CIECAM02 清晰度熱圖 | 顯示 RMSE 變化 | ✅ 11/18 `C-F1_before_after/`（旋轉後 CA-DFDS 不變、UniDepthV2 0.357→3.013 m） |
| C-J1 | P1 | 情境結果牆 | S1 倒車接近、S2 前車往返、S3 多車色連續（含未參與校正車色） | 每段 per_frame.csv | ✅ 12/12 CARLA 連續 30 fps 逐幀推論：`C-J1_continuous/S1_approach`、`S2_roundtrip`、`S3_colors`（三聯畫面＋1×4 比較＋逐幀誤差曲線＋片尾 RMSE 卡；RESULTS 補充 T） |
| C-D1 | P1 | 方法步驟滑桿 | 距離游標 1–7 m 移動：對焦 7 m vs. 15 m 模糊量曲線同步變化；f/1.4 vs. f/22 | 理論曲線數據 | ✅ 11/18 `C-D1_defocus_theory/`（薄透鏡理論曲線＋動畫；f/1.4 vs f/22 同幀成對圖 `aperture_pairs/`） |
| C-H1 | P1 | 排行榜表 | CARLA 480 張：各車色 RMSE；近距離實拍 RMSE（原始／旋轉）；方法附年份 | 與作品說明書、results 一致 | ✅ 11/18 `C-H1_leaderboard/`（CARLA 480 張＋旋轉；實拍數字不在表內） |
| C-I1 | P1 | 分析圖 | 誤差 vs. 距離、19 色結果、曝光／紋理魯棒性 | 由 results 產生 | ✅ 11/18 `C-I1_analysis/`（PNG＋`charts.json`） |
| C-G1 | P1 | GUI 操作錄影 | `gui_new_v3.py` 載入 → 自動遮罩 → 輸出距離，≤ 60 s | — | ✅ 12/12 `C-G1_gui/gui_v3_walkthrough.mp4`（57.6 s，實際操作，只擷取 GUI 視窗）＋淺色版截圖 `results/gui_v3_light_*.png` |
| C-M1 | P1 | 即時性 | 畫面角落顯示每張處理時間（GPU 版 CIECAM02） | 與 M3 計時一致 | ✅ 12/12 計時圖（11/18）＋C-J1／C-L1 影片角落顯示 GPU 每幀時間（中位數 31.5–35.9 ms） |
| C-K1 | P2 | 失敗案例 | 遮罩錯誤、逆光、超出 1–7 m、換車種未重校正 | 每例一句原因 | ✅ 11/18 `C-K1_failure_cases/`（逆光未量測） |
| C-L1 | P2 | 應用情境 | S4 停車場入庫、S5 倉儲 AGV（1–3 m） | 需註明為模擬 | ✅ 12/12 `C-L1_applications/S4_parking`（0.292 m）、`S5_agv`（低視角相機，CA-DFDS 1.246 m，校正高度不同而失敗，如實呈現） |
| C-R1 | 待量測 | 實拍連續 | 真實相機滑軌 20→110 cm（同 M6） | — | ⬜ |

情境 S1–S8 的設定細節見 `docs/DEMO_PLAN.md` 第七節。

> **2026-11-18 產出**：素材總表與重點數字見 [`results/demo/README.md`](../results/demo/README.md)；網頁壓縮版已放到 CA-DFDS repo `docs/assets/demo/`（含 `manifest.json`），原始檔同步到 Google Drive `CA-DFDS-finals/results/demo/`。
> **2026-12-12 補齊**：C-B1 ②③、C-J1、C-L1、C-G1、C-M1 影片角落計時（`scripts/gen_continuous.py` → `eval_continuous.py` → `make_continuous_assets.py`；RESULTS 補充 T）。網頁補充素材（遮罩盤點、通道權重互動、3 段短片）在 CA-DFDS repo `docs/web_demo_supplement/`。尚未完成：C-R1 實拍（需人工，issue #6）。網頁操作錄影 `walkthrough.mp4` 隨離散回放包附上。

[互動 Demo](https://dreamerforjay.github.io/CA-DFDS/demo/) 提供四方法同步比較、影片逐幀絕對誤差游標、距離與步驟滑桿、前後拖曳、排行榜、失敗案例與計時。48 張展示序列和 480 張評測集的 RMSE 分列，來源是 C-E1 的 `summary.json`。
