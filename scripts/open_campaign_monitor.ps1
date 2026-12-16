$Host.UI.RawUI.WindowTitle = 'SeamGuard | Experiment Campaign'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Set-Location -LiteralPath 'D:\mproject'
& 'D:\mproject\.venv\Scripts\python.exe' -X utf8 'D:\mproject\scripts\campaign_monitor.py'
