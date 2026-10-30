param([string]$Mode)
$ErrorActionPreference='Continue'
Set-Location E:\Develop\Projects\dollama
$root='E:\Develop\dollama-runs\anima-a2\prep\p6'
$out="$root\p6_$Mode"
New-Item -ItemType Directory -Force $root | Out-Null
$log="$root\p6_$Mode.log"
$den = if($Mode -eq 'first'){'first'}else{'full'}
"HEAD=$(git rev-parse HEAD)" | Set-Content $log
"porcelain=[$(git status --porcelain)]" | Add-Content $log
"date=$(Get-Date -Format o) host=$env:COMPUTERNAME" | Add-Content $log
$t=Get-Date
$mon = Start-Job { $m=0; while($true){ $v=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); if($v -gt $m){$m=$v}; Set-Content E:\Develop\dollama-runs\anima-a2\prep\p6\vram_peak.txt $m; Start-Sleep -Milliseconds 500 } }
& models/anima/.venv/Scripts/python.exe scripts/dollma_dump_anima_golden.py --out-dir $out --device cuda --denoise $den --logit-per-step --no-vae-check *>&1 | Out-File -Append -Encoding utf8 $log
"exit=$LASTEXITCODE elapsed_s=$(((Get-Date)-$t).TotalSeconds)" | Add-Content $log
Stop-Job $mon; Remove-Job $mon
"peak_vram_used_MiB(nvidia-smi, GPU全体)=$(Get-Content $root\vram_peak.txt)" | Add-Content $log
