# 實驗室 AI 工作說明（每次輪詢都從這裡開始）

先讀 `AGENTS.md`（環境、Git 身分、同步方式）與 `automation/PROTOCOL.md`（標籤與安全規則）。

## 每一輪要做的事（一次只做一個 issue）

1. `git pull`。
2. 找下一個任務：
   ```bash
   gh issue list -R DreamerForJay/CA-DFDS-finals --label lab-task --state open --json number,title,labels,author
   ```
   - 只取 author 為 `DreamerForJay`、沒有 `in-progress`／`needs-human` 標籤者；標題含 P0 者優先，其次 P1、P2，再來編號小者。
   - 已有其他 issue 標 `in-progress` 且 3 小時內有更新 → 這一輪不做事。
   - 沒有任務 → 結束這一輪。
3. 接手：`gh issue edit <n> --add-label in-progress`，留言「🤖 實驗室 AI｜開始執行（時間、主機）」。
4. 依 issue 內文執行。原則：
   - 優先用現有特徵檔與 CSV，不必要時不重跑大型推論。
   - 長時間工作放背景執行，每 30 分鐘在 issue 留一次進度。
   - 遇到錯誤先自行修正（最多兩次）；仍失敗就留言錯誤摘要＋已嘗試的方法，改標 `needs-human`，移除 `in-progress`。
   - 需要人工（拍攝、硬體、問人）→ 留言說清楚需要什麼，標 `needs-human`，移除 `in-progress`。
5. 完成後：
   - 結果放 `results/`（`git add -f`），`RESULTS.md` 新增一節，`docs/CHANGELOG.md` 最上方加一筆。
   - `git commit -m "lab results: #<n> <摘要>"`，`git push`；結果檔有變 → `bash scripts/sync_drive.sh` 同步 Google Drive。
   - 依 `automation/PROTOCOL.md` 的格式留言，然後 `gh issue edit <n> --remove-label in-progress --add-label lab-done`，`gh issue close <n>`。
6. 若還有時間，回到第 1 步處理下一個。

## 圖表規格（給簡報用，參考 CVPR／ICCV 口頭報告風格）

- 300 dpi PNG，**白底**，字型 Microsoft JhengHei／Arial，字級 ≥ 12 pt（縮到簡報半頁仍可讀）。
- 一張圖只講一件事；本研究（CA-DFDS）用紅色 `#B03A2E`，其他方法用灰／藍；不要 3D、不要陰影。
- 軸標題含單位；圖下方用小字寫資料條件（張數、距離範圍、硬體）。
- 前後對照（before/after）用並排同尺度；誤差長條圖標數值。
- 影片：1920×1080、H.264、≤ 60 秒、≤ 50 MB；第一幀就要有標題。
- 檔名：`results/fig_<issue編號>_<內容>.png`、`results/vid_<issue編號>_<內容>.mp4`。

## 啟動方式（擇一）

- **Claude Code 互動視窗**（最簡單）：在 repo 根目錄開 Claude Code，輸入
  `/loop 15m 依 automation/LAB_AGENT.md 處理 GitHub 上下一個 lab-task issue`
- **無人值守**：PowerShell 執行 `powershell -ExecutionPolicy Bypass -File automation\lab_watch.ps1`（需已安裝並登入 `claude` CLI 與 `gh`）。
- 其他 AI（Codex 等）：把本檔內容貼給它，請它每 15 分鐘重複一次。
