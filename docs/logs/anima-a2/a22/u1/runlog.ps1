# U1 ラッパ: runlog.ps1 -Name <tag> -Py <exe> -Argv <args...>  (研究機 pwsh7・repo 無編集・ログは u1 ディレクトリ)
param([string]$Name, [string]$ArgvStr)
$Argv = $ArgvStr -split "~"
$repo = 'E:\Develop\Projects\dollama'
Set-Location $repo
$u1 = 'E:\Develop\dollama-runs\anima-a2\a22\u1'
New-Item -ItemType Directory -Force $u1 | Out-Null
$log = Join-Path $u1 "$Name.log"
$py = Join-Path $repo 'models\anima\.venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
"== HEAD: $(git rev-parse HEAD)" | Out-File $log -Encoding utf8
"== porcelain: [$(git status --porcelain)]" | Out-File $log -Append -Encoding utf8
"== date: $(Get-Date -Format o)  host: $env:COMPUTERNAME" | Out-File $log -Append -Encoding utf8
"== cmd: $py $($Argv -join ' ')" | Out-File $log -Append -Encoding utf8
$o = "$log.stdout"; $e = "$log.stderr"
$t0 = Get-Date
$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process $py -ArgumentList $Argv -NoNewWindow -PassThru -RedirectStandardOutput $o -RedirectStandardError $e
$null = $p.Handle
$peak = 0; $maxv = 0
while (-not $p.HasExited) {
  try { foreach ($g in (Get-Process python* -ErrorAction Stop | Where-Object { $_.StartTime -ge $t0 })) { if ($g.PeakWorkingSet64 -gt $peak) { $peak = $g.PeakWorkingSet64 } } } catch {}
  try { $v = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()); if ($v -gt $maxv) { $maxv = $v } } catch {}
  Start-Sleep -Seconds 2
}
$p.WaitForExit(); $code = $p.ExitCode; $sw.Stop()
"== stdout ==" | Out-File $log -Append -Encoding utf8; Get-Content $o | Out-File $log -Append -Encoding utf8
"== stderr ==" | Out-File $log -Append -Encoding utf8; Get-Content $e | Out-File $log -Append -Encoding utf8
"== exit: $code  elapsed_s: $([math]::Round($sw.Elapsed.TotalSeconds,1))  peak_ws_GB: $([math]::Round($peak/1GB,2))  gpu_used_peak_MiB(system-wide): $maxv" | Out-File $log -Append -Encoding utf8
"== HEAD after: $(git rev-parse HEAD) porcelain: [$(git status --porcelain)]" | Out-File $log -Append -Encoding utf8
"$Name exit=$code elapsed_s=$([math]::Round($sw.Elapsed.TotalSeconds,1)) peak_ws_GB=$([math]::Round($peak/1GB,2)) gpu_peak_MiB=$maxv" | Add-Content (Join-Path $u1 'status.txt')
exit $code
