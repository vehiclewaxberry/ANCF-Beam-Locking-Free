# run_matlab.ps1 — 在 VSCode 终端中快速运行 MATLAB 脚本
# 用法: .\run_matlab.ps1 main_cantilever_fast
#       .\run_matlab.ps1 main_eigenfrequency
#       .\run_matlab.ps1               (默认运行 main_cantilever_fast)

param(
    [string]$ScriptName = "main_cantilever_fast"
)

$MatlabExe = "C:\Program Files\MATLAB\R2022b\bin\matlab.exe"

if (-not (Test-Path $MatlabExe)) {
    Write-Error "MATLAB not found at: $MatlabExe"
    exit 1
}

# 去掉 .m 后缀（如果用户输入了的话）
$ScriptName = $ScriptName -replace '\.m$', ''

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Running: $ScriptName.m" -ForegroundColor Cyan
Write-Host "  MATLAB:  R2022b" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $MatlabExe -batch $ScriptName
$sw.Stop()

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  Completed in $([math]::Round($sw.Elapsed.TotalSeconds, 1))s" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
