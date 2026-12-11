# C-J1 情境結果牆：CARLA 連續序列（2026-12-12）

| 情境 | 資料夾 | CA-DFDS RMSE | 說明 |
|---|---|---|---|
| S1 接近 | [S1_approach](S1_approach/) | 0.332 m | 紅色車 6.7 → 1.2 m，10 s（等同倒車時後方來車） |
| S2 往返 | [S2_roundtrip](S2_roundtrip/) | 0.248 m | 綠色車 1.2 → 6.7 → 1.2 m，16 s |
| S3 多車色 | [S3_colors](S3_colors/) | 0.354 m | 紅／綠／藍／黃各 6.7 → 1.2 m（都不在校正集） |

每個資料夾有 `video.mp4`（三聯畫面）、`compare.mp4`（四方法同步比較），以及各自的精華版、`per_frame.csv`、`summary.json`、`README.md`。四方法對照、設定與限制見 [RESULTS 補充 T](../../../RESULTS.md)。應用情境 S4／S5 見 [C-L1_applications](../C-L1_applications/)。
