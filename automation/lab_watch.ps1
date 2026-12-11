# 實驗室主機無人值守輪詢：每 15 分鐘檢查一次 lab-task issue，有任務就呼叫 Claude Code（headless）處理一個。
# 用法：powershell -ExecutionPolicy Bypass -File automation\lab_watch.ps1
# 停止：Ctrl+C
$ErrorActionPreference = 'Continue'
$repo = 'DreamerForJay/CA-DFDS-finals'
Set-Location (Split-Path $PSScriptRoot -Parent)
while ($true) {
    git pull -q
    $issues = gh issue list -R $repo --label lab-task --state open --json number,title,labels,author | ConvertFrom-Json
    $busy = $issues | Where-Object { $_.labels.name -contains 'in-progress' }
    $todo = $issues | Where-Object { $_.author.login -eq 'DreamerForJay' -and -not ($_.labels.name -contains 'in-progress') -and -not ($_.labels.name -contains 'needs-human') }
    $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm'
    if ($busy) {
        Write-Host "$stamp 有任務執行中（#$($busy[0].number)），略過"
    } elseif ($todo) {
        Write-Host "$stamp 待辦 $($todo.Count) 個，啟動 Claude Code"
        claude -p "依 automation/LAB_AGENT.md 處理 GitHub 上下一個 lab-task issue（只做一個），完成後依 PROTOCOL.md 回報。" `
            --allowedTools "Bash,Read,Edit,Write,Glob,Grep" --permission-mode acceptEdits 2>&1 |
            Tee-Object -FilePath "logs\lab_watch_$(Get-Date -Format yyyyMMdd_HHmm).log"
    } else {
        Write-Host "$stamp 沒有待辦"
    }
    Start-Sleep -Seconds 900
}
