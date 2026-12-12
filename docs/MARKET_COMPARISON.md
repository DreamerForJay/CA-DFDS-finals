# 測距感測器成本與規格比較（issue #8）

整理：Claude（實驗室主機）　查詢日期：**2026-12-12**（所有網址都在這天開啟或查詢）

規則：每個數字都附來源 [編號]。查不到或無法在原始頁面確認的填「—」，不估計。價格是單價或零售價，不是量產價；量產價通常要洽詢廠商。

## 1. 規格與價格

| 類型 | 代表產品 | 價格（美元） | 有效距離 | 精度 | 更新率 | 來源 |
|---|---|---|---|---|---|---|
| 單眼相機（低成本模組） | Raspberry Pi Camera Module 3（Sony IMX708） | 25 起 | —（相機本身不測距） | — | 1080p50、720p120 | [1] |
| 單眼相機（車規 GMSL2） | Leopard Imaging LI-IMX390-GMSL2-200H（Sony IMX390） | 429 | — | — | 30 fps | [2] |
| **CA-DFDS（本研究）** | 單眼相機（f/1.4）＋本研究演算法 | 相機成本（同上兩列） | 1.2–6.7 m（已驗證；模擬） | RMSE 0.337 m（480 張 CARLA） | GPU 約 38 FPS、CPU 4 執行緒約 20 FPS（不含遮罩） | 本 repo `RESULTS.md` 補充 H、AB |
| 雙目相機 | Stereolabs ZED 2i | 499 | 0.3–20 m（理想 0.3–12 m，2.1 mm 鏡頭） | — | 深度最高 100 Hz | [3] |
| 雙目相機（主動紅外） | Intel RealSense D435i | —（各經銷商價差大，未取得官方價） | 理想 0.3–3 m，最近約 28 cm | — | — | [4] |
| 2D 光達 | Slamtec RPLIDAR A1（A1M8） | 99 | 0.15–12 m | ≤3 m：1% 距離；3–5 m：2%；5–25 m：2.5% | 5.5 Hz（每秒 8,000 點） | [5][6] |
| 3D 光達（入門） | Livox Mid-360 | —（官方商店在本地區不顯示價格） | 40 m @10% 反射率；70 m @80%；近距盲區 0.1 m | 測距精度 ≤2 cm（@10 m）、≤3 cm（@0.2 m） | 10 Hz，每秒 200,000 點 | [7] |
| 3D 光達（機械式） | Ouster OS1-32 | —（官方頁面未列價格） | 120 m | — | — | [8] |
| 超音波雷達（倒車） | Bosch 超音波感測器第 6 代（USS 6.0／6.1／6.5） | —（售後零件，無公開單價） | 最小 15 cm；最大 2.5／4.5／5.5 m | 物體存在偵測 6／6／3 cm | — | [9] |
| 安全雷射掃描器（AGV） | SICK nanoScan3（NANS3-CAAZ30AN1） | — | 保護區 3 m、警告區 10 m、測距 40 m；掃描角 275° | 角解析度 0.17°；解析度可設 20–200 mm | 反應時間 70 ms | [10] |

## 2. 目標應用的既有方案

| 應用 | 常見感測器 | 依據 |
|---|---|---|
| 倒車／停車輔助 | 超音波雷達。Bosch 第 6 代用於停車與低速操控，也支援煞車與自動停車；量測 0.15–5.5 m | [9] |
| AGV 防撞 | 安全雷射掃描器。nanoScan3 為 Type 3（IEC 61496）、SIL 2（IEC 61508）、PL d，依速度切換保護區 | [10] |
| 機器人導航／定位 | 2D／3D 光達、雙目相機（RPLIDAR、Mid-360、ZED、RealSense） | [3]–[7] |

## 3. CA-DFDS 的定位（結論）

- **可能取代或補充的場景：1–7 m 低速近距離測距。**
  - 本研究驗證範圍 1.2–6.7 m（CARLA 模擬），與倒車超音波的 0.15–5.5 m [9] 大致重疊。
  - 只需要一顆一般相機，不必另加測距硬體：低成本模組 25 美元起 [1]，車規 429 美元 [2]，已裝倒車鏡頭的車則不另加成本。雙目相機 499 美元 [3]，3D 光達也比單顆相機貴。
  - 同一顆相機還能提供影像，可做車輛辨識（YOLO）與車種選曲線（補充 AA）。
- **只能輔助、不能取代的場景：**
  - **安全認證的防撞**：AGV 用的安全掃描器有 SIL 2／PL d 認證 [10]，CA-DFDS 沒有任何安全認證，也沒有實車驗證，只能做輔助或警示。
  - **遠距離與高精度**：光達精度是公分級（Mid-360 ≤2 cm [7]），CA-DFDS 是 0.3 m 級，且驗證只到 6.7 m。
  - **未校正過的車種**：需要先校正（約 39 張，補充 U）。未知車種平均誤差 0.73 m（補充 AA）。
- **尚未驗證、簡報不能宣稱的部分**：實拍準確度、夜間／逆光、雨天、相機安裝高度改變（補充 T 的 S5 失敗）。

## 來源（查詢日期皆為 2026-12-12）

1. Raspberry Pi Camera Module 3 — <https://www.raspberrypi.com/products/camera-module-3/>
2. Leopard Imaging LI-IMX390-GMSL2-200H 產品頁 — <https://leopardimaging.com/?p=27577>
3. Stereolabs ZED 2i 官方商店 — <https://www.stereolabs.com/store/products/zed-2i>
4. RealSense D435i 經銷商頁（Knox Labs，範圍規格；價格頁寫「洽詢」） — <https://www.knoxlabs.com/products/realsense-d435i-depth-camera>
5. Slamtec RPLIDAR A1 規格頁 — <https://www.slamtec.com/en/lidar/a1spec>
6. DFRobot RPLIDAR A1M8-R6（SKU DFR0315）價格頁 — <https://www.dfrobot.com/product-1125.html>
7. Livox Mid-360 規格頁 — <https://www.livoxtech.com/mid-360/specs>
8. Ouster OS1-32 官方文章 — <https://ouster.com/blog/os1-32-high-resolution-low-cost-lidar-sensor/>
9. Bosch Ultrasonic Sensors Generation 6 Factsheet（AA-TR/PAE，03/2023） — <https://www.boschaftermarket.com/xrm/media/images/services/news_3/23_1_ultrasonic_sensors_generation_6/factsheet_bosch_uss6_en.pdf>
10. SICK nanoScan3 NANS3-CAAZ30AN1 資料表（2026-11-03 版） — <https://www.sick.com/media/pdf/0/80/980/dataSheet_NANS3-CAAZ30AN1_1100334_en.pdf>

### 查不到、填「—」的項目

- Ouster、Livox、RealSense 的官方現價：
  - Ouster 官方頁面沒有寫價格。
  - Livox 官方商店在本地區不顯示價格。
  - RealSense 官方商店無法連線，經銷商價差很大。
  - 新聞稿與經銷商報價有，但不是原始官方頁面，所以未採用。
- 超音波倒車雷達套件的零售價：Bosch 售後零件沒有公開單價。
- Velodyne 入門款：產品線已整併，官方頁面未列價格與現行型號，未納入。
- 雙目相機與超音波的「精度」：官方頁面沒有列可比較的數字。
- 若要補價格，建議直接向經銷商詢價並記錄日期。
