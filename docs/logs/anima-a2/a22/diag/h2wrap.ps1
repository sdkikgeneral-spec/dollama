param([string]$Name, [string]$Script, [string]$ExeNames = 'test_anima_block_parity')
$repo = 'E:\Develop\Projects\dollama'
Set-Location $repo
$hd = 'E:\Develop\dollama-runs\anima-a2\a22\diag'
New-Item -ItemType Directory -Force $hd | Out-Null
$log = Join-Path $hd "$Name.log"
"== HEAD: $(git rev-parse HEAD)" | Out-File $log -Encoding utf8
"== porcelain: [$(git status --porcelain)]" | Out-File $log -Append -Encoding utf8
"== date: $(Get-Date -Format o)  host: $env:COMPUTERNAME" | Out-File $log -Append -Encoding utf8
"== cmd: $(Get-Content $Script -Raw)" | Out-File $log -Append -Encoding utf8
$o = "$log.stdout"; $e = "$log.stderr"
$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process pwsh -ArgumentList @('-NoProfile','-File',$Script) -NoNewWindow -PassThru -RedirectStandardOutput $o -RedirectStandardError $e
$null = $p.Handle
$names = $ExeNames -split ','
$peak = 0; $maxv = 0
while (-not $p.HasExited) {
  try { foreach ($g in (Get-Process -Name $names -ErrorAction SilentlyContinue)) { if ($g.PeakWorkingSet64 -gt $peak) { $peak = $g.PeakWorkingSet64 } } } catch {}
  try { $v = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()); if ($v -gt $maxv) { $maxv = $v } } catch {}
  Start-Sleep -Seconds 1
}
$p.WaitForExit(); $code = $p.ExitCode; $sw.Stop()
"== stdout ==" | Out-File $log -Append -Encoding utf8; Get-Content $o | Out-File $log -Append -Encoding utf8
"== stderr ==" | Out-File $log -Append -Encoding utf8; Get-Content $e | Out-File $log -Append -Encoding utf8
"== exit: $code  elapsed_s: $([math]::Round($sw.Elapsed.TotalSeconds,1))  peak_ws_GB($ExeNames): $([math]::Round($peak/1GB,2))  gpu_used_peak_MiB(system-wide): $maxv" | Out-File $log -Append -Encoding utf8
"== HEAD after: $(git rev-parse HEAD) porcelain: [$(git status --porcelain)]" | Out-File $log -Append -Encoding utf8
"$Name exit=$code elapsed_s=$([math]::Round($sw.Elapsed.TotalSeconds,1)) peak_ws_GB=$([math]::Round($peak/1GB,2)) gpu_peak_MiB=$maxv" | Add-Content (Join-Path $hd 'status.txt')
exit $code
