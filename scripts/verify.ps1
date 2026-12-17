<#
.SYNOPSIS
  NNDL P2 统一验收门禁：静态检查（ruff / pyright）+ 核心测试，四态汇总 PASS/SKIP/WARN/FAIL。
.DESCRIPTION
  只调用本项目 .venv 内已安装的工具；未安装的工具记为 [SKIP]（不是失败），绝不擅自安装、不改 dev 依赖。
  类型检查采用「基线锁定」：既有技术债记在 scripts/pyright-baseline.txt，新增错误或计数上涨即判失败，
  修好了提示可收紧基线（WARN，不阻塞）。存在 FAIL 时以 exit 1 结束；仅 SKIP/WARN 时 exit 0。
.PARAMETER Slow
  额外跑 slow 标记用例（真实加载 Qwen2.5-3B，约 6.5GB 显存、冷启动 40s 以上）。
.PARAMETER SkipLint
  跳过 ruff / pyright 静态检查，只跑测试（本地快速迭代用）。
.PARAMETER UpdateTypeBaseline
  按当前 pyright 结果重写基线文件。仅在确认新增错误可接受时才用。
.EXAMPLE
  pwsh -NoProfile -File .\scripts\verify.ps1
.EXAMPLE
  pwsh -NoProfile -File .\scripts\verify.ps1 -Slow
#>
[CmdletBinding()]
param(
  [switch]$Slow,
  [switch]$SkipLint,
  [switch]$UpdateTypeBaseline
)

$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root '.venv\Scripts\python.exe'
$BaselineFile = Join-Path $PSScriptRoot 'pyright-baseline.txt'

if (-not (Test-Path $Py)) {
  Write-Host "[FAIL] 找不到项目虚拟环境解释器：$Py" -ForegroundColor Red
  Write-Host "       请先在本项目根目录创建 .venv（uv venv .venv）并安装依赖，勿使用全局/conda base 的 python。" -ForegroundColor Yellow
  exit 2
}

$results = [System.Collections.Generic.List[object]]::new()

function Add-Result {
  param([string]$Name, [string]$Status, [int]$Code, [double]$Seconds, [string]$Note = '')
  $results.Add([pscustomobject]@{
      Step = $Name; Status = $Status; Code = $Code; Seconds = $Seconds; Note = $Note
    })
}

# 运行一步命令：exit 0 => PASS，非 0 => FAIL
function Invoke-Step {
  param([string]$Name, [scriptblock]$Body)
  Write-Host ""
  Write-Host "=== $Name ===" -ForegroundColor Cyan
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $code = 0
  try {
    # 直接打到控制台（Out-Host），不要流回管道，否则调用方的 Out-Null 会吞掉 ruff/pytest 的全部输出
    & $Body 2>&1 | Out-Host
    $code = $LASTEXITCODE
    if ($null -eq $code) { $code = 0 }
  } catch {
    Write-Host $_ -ForegroundColor Red
    $code = 1
  }
  $sw.Stop()
  $secs = [math]::Round($sw.Elapsed.TotalSeconds, 1)
  if ($code -eq 0) {
    Add-Result -Name $Name -Status 'PASS' -Code 0 -Seconds $secs
  } else {
    Add-Result -Name $Name -Status 'FAIL' -Code $code -Seconds $secs
    Write-Host "[FAIL] $Name (exit=$code)" -ForegroundColor Red
  }
}

# 工具可用性探测（不安装、不改依赖）
function Test-PyModule {
  param([string]$Module)
  try {
    & $Py -c "import $Module" 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
  } catch { return $false }
}

# 1) ruff：lint + 格式一致性（pyproject 里 output-format=concise，一条问题一行）
$ruffOk = Test-PyModule 'ruff'
if ($SkipLint) {
  Add-Result -Name 'ruff check' -Status 'SKIP' -Code 0 -Seconds 0 -Note '-SkipLint'
  Add-Result -Name 'ruff format --check' -Status 'SKIP' -Code 0 -Seconds 0 -Note '-SkipLint'
} elseif (-not $ruffOk) {
  Write-Host "`n=== ruff === [SKIP] 未安装，按全局口径暂不引入（本项目 .venv 应含 ruff）" -ForegroundColor Yellow
  Add-Result -Name 'ruff check' -Status 'SKIP' -Code 0 -Seconds 0 -Note '未安装'
  Add-Result -Name 'ruff format --check' -Status 'SKIP' -Code 0 -Seconds 0 -Note '未安装'
} else {
  Invoke-Step 'ruff check' { & $Py -m ruff check . }
  Invoke-Step 'ruff format --check' { & $Py -m ruff format --check . }
}

# 2) pyright + 基线对比（既有技术债锁定，只许减不许增）
$pyrightOk = Test-PyModule 'pyright'
if ($SkipLint) {
  Add-Result -Name 'pyright (基线对比)' -Status 'SKIP' -Code 0 -Seconds 0 -Note '-SkipLint'
} elseif (-not $pyrightOk) {
  Write-Host "`n=== pyright === [SKIP] 未安装，按全局口径暂不引入" -ForegroundColor Yellow
  Add-Result -Name 'pyright (基线对比)' -Status 'SKIP' -Code 0 -Seconds 0 -Note '未安装'
} else {
  Write-Host "`n=== pyright (基线对比) ===" -ForegroundColor Cyan
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $status = 'PASS'
  $note = ''
  try {
    $json = (& $Py -m pyright --outputjson 2>$null | Out-String)
    $root = (Get-Location).Path + '\'
    $diag = @(($json | ConvertFrom-Json).generalDiagnostics | Where-Object { $_.severity -eq 'error' })

    # 当前结果按「相对路径|规则」聚合
    $current = @{}
    foreach ($d in $diag) {
      $rel = $d.file -replace [regex]::Escape($root), ''
      $key = "$rel|$($d.rule)"
      if ($current.ContainsKey($key)) { $current[$key]++ } else { $current[$key] = 1 }
    }

    if ($UpdateTypeBaseline) {
      $body = @($current.Keys | Sort-Object | ForEach-Object { "$_|$($current[$_])" })
      $hdr = @(
        '# pyright 类型检查基线（既有技术债，逐条锁定，只许减不许增）',
        '# 格式：相对路径|规则|当前错误数。新增条目或计数上涨 => verify.ps1 判定失败。',
        '# 更新基线：pwsh -NoProfile -File .\scripts\verify.ps1 -UpdateTypeBaseline',
        "# 总计 $($diag.Count) errors"
      )
      Set-Content -Path $BaselineFile -Value ($hdr + $body) -Encoding utf8
      Write-Host "[基线已更新] $BaselineFile ($($diag.Count) errors)" -ForegroundColor Yellow
      $status = 'PASS'; $note = "基线已重写（$($diag.Count) errors）"
    } else {
      $baseline = @{}
      if (Test-Path $BaselineFile) {
        foreach ($line in Get-Content $BaselineFile) {
          if ($line -match '^\s*#' -or [string]::IsNullOrWhiteSpace($line)) { continue }
          $parts = $line -split '\|'
          if ($parts.Count -eq 3) { $baseline["$($parts[0])|$($parts[1])"] = [int]$parts[2] }
        }
      } else {
        Write-Host "[WARN] 基线文件不存在：$BaselineFile，本次按 0 容忍处理" -ForegroundColor Yellow
        $status = 'WARN'; $note = '基线文件缺失'
      }

      $regressions = @()
      foreach ($k in $current.Keys) {
        $allowed = if ($baseline.ContainsKey($k)) { $baseline[$k] } else { 0 }
        if ($current[$k] -gt $allowed) { $regressions += "$k : $allowed -> $($current[$k])" }
      }

      $fixed = 0
      foreach ($k in $baseline.Keys) {
        $now = if ($current.ContainsKey($k)) { $current[$k] } else { 0 }
        if ($now -lt $baseline[$k]) { $fixed += ($baseline[$k] - $now) }
      }

      $baseItems = (Get-Content $BaselineFile | Where-Object { $_ -notmatch '^\s*#' -and $_ -match '\S' }).Count
      Write-Host "当前 pyright 错误 $($diag.Count) 条；基线内 $baseItems 项"

      if ($regressions.Count -gt 0) {
        Write-Host "新增/上涨的类型错误（必须修掉，不要靠改基线糊弄）：" -ForegroundColor Red
        $regressions | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
        $status = 'FAIL'; $note = "新增 $($regressions.Count) 项"
      } elseif ($fixed -gt 0) {
        Write-Host "比基线少 $fixed 条（好）——可跑 -UpdateTypeBaseline 收紧基线" -ForegroundColor Green
        $status = 'WARN'; $note = "可比基线少 $fixed 条，建议收紧"
      } else {
        $note = "$($diag.Count) 条均在基线内"
      }
    }
  } catch {
    Write-Host $_ -ForegroundColor Red
    $status = 'FAIL'; $note = '执行异常'
  }
  $sw.Stop()
  Add-Result -Name 'pyright (基线对比)' -Status $status -Code $(if ($status -eq 'FAIL') { 1 } else { 0 }) -Seconds ([math]::Round($sw.Elapsed.TotalSeconds, 1)) -Note $note
}

# 3) 单元/契约测试：默认 -m "not slow"，需要真模型时加 -Slow
# 注意：不要在这里再传 -q，pyproject 的 addopts 已含 -q；叠加成 -qq 会把 "52 passed" 汇总行也吞掉。
$pytestArgs = @('-m', 'pytest', 'project2_qa_system/tests', '--tb=short', '--maxfail=3')
if ($Slow) {
  # 显式覆盖 pyproject addopts 里的 -m "not slow"（后出现的 -m 生效）
  $pytestArgs += @('-m', 'slow')
}
Invoke-Step 'pytest' { & $Py @pytestArgs }

# 4) 其他技术栈检查：本项目不适用，显式记为 SKIP（不安装、不引入）
Add-Result -Name 'eslint / 前端 lint' -Status 'SKIP' -Code 0 -Seconds 0 -Note '前端在 Antigravity 侧开发中，暂不纳入'
Add-Result -Name 'clippy (Rust)' -Status 'SKIP' -Code 0 -Seconds 0 -Note '本项目无 Rust 代码'

# 5) 汇总（四态）
Write-Host ""
Write-Host "===== 验收汇总 =====" -ForegroundColor Cyan
$results | Format-Table -AutoSize -Property Step, Status, Code, Seconds, Note | Out-String | Write-Host

$failed = @($results | Where-Object { $_.Status -eq 'FAIL' })
$skipped = @($results | Where-Object { $_.Status -eq 'SKIP' })
$warned = @($results | Where-Object { $_.Status -eq 'WARN' })
if ($failed.Count -gt 0) {
  Write-Host ("FAIL - 失败步骤：" + ($failed.Step -join ', ')) -ForegroundColor Red
  exit 1
}
if ($skipped.Count -gt 0 -or $warned.Count -gt 0) {
  Write-Host ("PASS（含 SKIP $($skipped.Count) 项 / WARN $($warned.Count) 项，详见上表）") -ForegroundColor Green
} else {
  Write-Host "PASS - 全部检查通过" -ForegroundColor Green
}
if (-not $Slow) { Write-Host "（slow 用例已跳过；如需真实 3B 冒烟：pwsh -NoProfile -File .\scripts\verify.ps1 -Slow）" }
exit 0
