# run_all.ps1 — 顺序运行所有主程序
# 用法: .\run_all.ps1

$MatlabExe = "C:\Program Files\MATLAB\R2022b\bin\matlab.exe"

$scripts = @(
    "main_cantilever_fast",
    "main_formulation_comparison",
    "main_integration_comparison",
    "main_convergence_plot",
    "main_eigenfrequency",
    "main_deformation_plot",
    "main_auricchio_verification"
)

# 柔性摆耗时较长，单独列出
$slow_scripts = @(
    "main_flexible_pendulum"
)

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  ANCF Solver — Running all examples" -ForegroundColor Cyan
Write-Host "  Total: $($scripts.Count + $slow_scripts.Count) scripts" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan

$total_sw = [System.Diagnostics.Stopwatch]::StartNew()
$results = @()

foreach ($s in ($scripts + $slow_scripts)) {
    Write-Host "`n--- [$s] ---" -ForegroundColor Yellow
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $MatlabExe -batch $s
    $sw.Stop()
    $t = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    $results += [PSCustomObject]@{ Script=$s; Time="${t}s" }
    Write-Host "  -> $s completed in ${t}s" -ForegroundColor Green
}

$total_sw.Stop()

Write-Host "`n================================================" -ForegroundColor Cyan
Write-Host "  Summary" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
$results | Format-Table -AutoSize
Write-Host "Total time: $([math]::Round($total_sw.Elapsed.TotalSeconds, 1))s" -ForegroundColor Green
