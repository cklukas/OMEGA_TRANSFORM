# Copyright (c) 2026 by C. Klukas
# SPDX-License-Identifier: GPL-3.0-only
#
# One benchmark job on a Windows host, the counterpart of scripts/remote-bench.sh,
# started by the grid dispatcher (omega_transform.grid) as a scheduled task in the
# host's copy of the code. The job file (JSON) names the models, the examples,
# further `omega bench` options, PATH additions (e.g. LLVM for the C++ examples)
# and environment variables. It writes PID while it runs and DONE (the exit code)
# at the end; STOP lets the running runs finish and starts no new ones.
# (Windows PowerShell 5 drops empty arguments to programs: write `--option=`, not `--option ''`.)
param([Parameter(Mandatory = $true)][string]$Job)
$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent $PSScriptRoot)
$out = Split-Path -Parent $Job
$spec = Get-Content -Raw -Encoding UTF8 $Job | ConvertFrom-Json
foreach ($d in 'results', 'runs', 'logs', 'tmp') { New-Item -ItemType Directory -Force (Join-Path $out $d) | Out-Null }
Set-Content (Join-Path $out 'PID') $PID
$code = 1
try {
  if ($spec.path_prepend) { $env:PATH = (($spec.path_prepend) -join ';') + ';' + $env:PATH }
  foreach ($p in $spec.env.PSObject.Properties) { Set-Item "env:$($p.Name)" $p.Value }
  $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
  $env:TMP = Join-Path $out 'tmp'; $env:TEMP = $env:TMP
  $env:OMEGA_HOST_LABEL = $spec.label
  $py = $spec.python
  $base = 'http://127.0.0.1:11434'
  "== $(Get-Date -Format s) code $(Get-Content COMMIT -ErrorAction SilentlyContinue), $($spec.label)"
  "== $($spec.models.Count) model(s): $($spec.models -join ' ')"
  & $py -m omega_transform sandbox
  if ($LASTEXITCODE) { 'no sandbox on this host: not running'; $code = 3; return }
  $ready = @()
  foreach ($m in $spec.models) {
    & ollama show $m *> $null
    if ($LASTEXITCODE -eq 0) { $ready += $m; continue }
    if ($spec.pull) {
      & ollama pull $m *>> (Join-Path $out 'logs\pull.log')
      if ($LASTEXITCODE -eq 0) { $ready += $m; continue }
    }
    "not available here, left out: $m"
  }
  if (-not $ready) { 'no model available'; $code = 4; return }
  '== model check'
  & $py -u -m omega_transform models --base-url $base --models @ready --max-size-gb 1000 `
    --reserve-gb $spec.reserve_gb --wait-ram-minutes 60 --out (Join-Path $out 'model-check.json')
  "== benchmark: $($ready.Count) model(s) x $($spec.examples.Count) example(s)"
  $extra = @($spec.args)
  & $py -u -m omega_transform bench --parallel --base-url $base --models @ready `
    --examples @($spec.examples) --feasible (Join-Path $out 'model-check.json') `
    --max-size-gb 1000 --reserve-gb $spec.reserve_gb --out (Join-Path $out 'results') `
    --runs (Join-Path $out 'runs') '--report=' --lane-logs (Join-Path $out 'logs') `
    --stop-file (Join-Path $out 'STOP') --skip-existing @extra
  $code = $LASTEXITCODE
  "== $(Get-Date -Format s) finished ($code)"
}
finally {
  Set-Content (Join-Path $out 'DONE') $code
  Remove-Item -ErrorAction SilentlyContinue (Join-Path $out 'PID')
}
