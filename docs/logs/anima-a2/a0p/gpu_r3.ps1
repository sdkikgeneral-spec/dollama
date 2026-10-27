Set-Location E:\Develop\Projects\dollama
$env:PYTHONIOENCODING='utf-8'
$d='E:\Develop\dollama-runs\anima-a2\a0p'
$busy='E:\Develop\dollama-runs\GPU_BUSY.txt'
$py='E:\Develop\Projects\dollama\models\anima\.venv\Scripts\python.exe'
$st="$d\gpu.status"
if (Test-Path $busy) { "ABORT busy exists" | Add-Content $st; "done" | Add-Content $st; exit 2 }
"gpu-benchmarker / Anima A2 R3 A0' redump / start $(Get-Date -Format s)" | Set-Content $busy
function Run-Job($name, $argv) {
  $t=Get-Date; $maxv=0; $maxr=0
  $p=Start-Process -FilePath $py -ArgumentList (@('scripts\dollma_dump_anima_golden.py')+$argv) -NoNewWindow -PassThru -RedirectStandardOutput "$d\$name.log" -RedirectStandardError "$d\$name.err"
  $null=$p.Handle
  while (-not $p.HasExited) {
    $v=[int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select -First 1).Trim())
    if ($v -gt $maxv) {$maxv=$v}
    $p.Refresh(); if ($p.PeakWorkingSet64 -gt $maxr) {$maxr=$p.PeakWorkingSet64}
    $fr=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024
    if ($fr -lt 1500) { "WARN low free RAM ${fr}MB during $name" | Add-Content $st }
    Start-Sleep -Seconds 3
  }
  $p.WaitForExit(); $p.Refresh()
  if ($p.PeakWorkingSet64 -gt $maxr) {$maxr=$p.PeakWorkingSet64}
  "$name exit=$($p.ExitCode) sec=$([int]((Get-Date)-$t).TotalSeconds) peakRAM_MB=$([int]($maxr/1MB)) gpuUsedPeak_MiB=$maxv" | Add-Content $st
  return $p.ExitCode
}
function Cmp($name, $argv) {
  & $py scripts\dollma_dump_anima_golden.py --compare @argv > "$d\$name.log" 2>&1
  "$name exit=$LASTEXITCODE" | Add-Content $st
  return $LASTEXITCODE
}
try {
  $ex=@('--device','cuda','--denoise','full')
  $r=Run-Job 'redump' (@('--out-dir','models\anima\golden_redump')+$ex+@('--determinism'))
  if ($r -ne 0) { "STOP redump failed" | Add-Content $st; return }
  $r=Cmp 'cmp_redump_vs_golden' @('models\anima\golden\anima_io.safetensors','models\anima\golden_redump\anima_io.safetensors')
  if ($r -ne 0) { "STOP step1 compare not bit-exact" | Add-Content $st; return }
  $ext=@('--capture-blocks','a2','--extra-hooks','--tf-bf16')
  $r=Run-Job 'a2' (@('--out-dir','models\anima\golden_a2')+$ex+$ext)
  $r=Run-Job 'a2_b' (@('--out-dir','models\anima\golden_a2_b')+$ex+$ext)
  $null=Cmp 'cmp_a2_vs_golden_common' @('models\anima\golden\anima_io.safetensors','models\anima\golden_a2\anima_io.safetensors','--common')
  $null=Cmp 'cmp_a2_vs_a2b' @('models\anima\golden_a2\anima_io.safetensors','models\anima\golden_a2_b\anima_io.safetensors')
} finally { Remove-Item $busy -Force -ErrorAction SilentlyContinue; "done $(Get-Date -Format s)" | Add-Content $st }
