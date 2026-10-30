# R-b2 ラッパ: run_sim.ps1 <tag> <out-dir> [追加引数...]  (研究機 pwsh7・repo は編集しない)
param([string]$Tag, [string]$OutDir, [Parameter(ValueFromRemainingArguments=$true)][string[]]$Extra)
$repo = 'E:\Develop\Projects\dollama'
Set-Location $repo
New-Item -ItemType Directory -Force $OutDir | Out-Null
$log = Join-Path 'E:\Develop\dollama-runs\anima-a2\prep\p3' "$Tag.log"
$py = Join-Path $repo 'models\anima\.venv\Scripts\python.exe'
$args1 = @('scripts/dollma_anima_block_sim.py','--golden','models/anima/golden_a2/anima_io.safetensors',
 '--weights','models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors',
 '--name-map','docs/logs/anima-a2/prep/p2/anima_name_map.json','--ruler-json','docs/logs/anima-a2/prep/p1/ruler.json',
 '--out-dir',$OutDir) + $Extra
"== HEAD: $(git rev-parse HEAD)" | Out-File $log -Encoding utf8
"== porcelain: [$(git status --porcelain)]" | Out-File $log -Append -Encoding utf8
"== date: $(Get-Date -Format o)  host: $env:COMPUTERNAME" | Out-File $log -Append -Encoding utf8
"== cmd: $py $($args1 -join ' ')" | Out-File $log -Append -Encoding utf8
$o = "$log.stdout"; $e = "$log.stderr"
$t0 = Get-Date
$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process $py -ArgumentList $args1 -NoNewWindow -PassThru -RedirectStandardOutput $o -RedirectStandardError $e
$null = $p.Handle
$peak = 0
while (-not $p.HasExited) { try { foreach ($g in (Get-Process python* -ErrorAction Stop | Where-Object { $_.StartTime -ge $t0 })) { if ($g.PeakWorkingSet64 -gt $peak) { $peak = $g.PeakWorkingSet64 } } } catch {}; Start-Sleep -Milliseconds 500 }
$p.WaitForExit(); $code = $p.ExitCode; $sw.Stop()
"== stdout ==" | Out-File $log -Append -Encoding utf8; Get-Content $o | Out-File $log -Append -Encoding utf8
"== stderr ==" | Out-File $log -Append -Encoding utf8; Get-Content $e | Out-File $log -Append -Encoding utf8
"== exit: $code  elapsed_s: $([math]::Round($sw.Elapsed.TotalSeconds,1))  peak_ws_GB: $([math]::Round($peak/1GB,2))" | Out-File $log -Append -Encoding utf8
"== HEAD after: $(git rev-parse HEAD) porcelain: [$(git status --porcelain)]" | Out-File $log -Append -Encoding utf8
"exit=$code elapsed_s=$([math]::Round($sw.Elapsed.TotalSeconds,1)) peak_ws_GB=$([math]::Round($peak/1GB,2))"
