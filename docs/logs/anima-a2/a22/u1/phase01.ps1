# U1 手順 0-1 (GPU)。ゲート外れで止める。
$w = 'E:\Develop\dollama-runs\anima-a2\a22\u1\runlog.ps1'
$base = @('scripts\dollma_dump_anima_golden.py')
$ex = @('--device','cuda','--denoise','full','--capture-blocks','a2','--extra-hooks','--tf-bf16')
$st = 'E:\Develop\dollama-runs\anima-a2\a22\u1\status.txt'
& pwsh -NoProfile -File $w -Name s0_cond_redump -ArgvStr (($base + @('--out-dir','E:\Develop\dollama-runs\anima-a2\a22\u1\cond_redump') + $ex) -join "~"); if ($LASTEXITCODE -ne 0) { "STOP s0 dump" | Add-Content $st; exit 1 }
& pwsh -NoProfile -File $w -Name s0_compare -ArgvStr (($base + @('--compare','models\anima\golden_a2\anima_io.safetensors','E:\Develop\dollama-runs\anima-a2\a22\u1\cond_redump\anima_io.safetensors','--common')) -join "~"); if ($LASTEXITCODE -ne 0) { "STOP s0 compare" | Add-Content $st; exit 1 }
& pwsh -NoProfile -File $w -Name s1_uncond_dump -ArgvStr (($base + @('--out-dir','models\anima\golden_a2u') + $ex + @('--capture-phase','uncond')) -join "~"); if ($LASTEXITCODE -ne 0) { "STOP s1 dump" | Add-Content $st; exit 1 }
& pwsh -NoProfile -File $w -Name s1_check_uncond -ArgvStr (($base + @('--check-uncond','models\anima\golden_a2\anima_io.safetensors','models\anima\golden_a2u\anima_io.safetensors')) -join "~"); if ($LASTEXITCODE -ne 0) { "STOP s1 check-uncond" | Add-Content $st; exit 1 }
& pwsh -NoProfile -File $w -Name s1_compare_common -ArgvStr (($base + @('--compare','models\anima\golden_a2\anima_io.safetensors','models\anima\golden_a2u\anima_io.safetensors','--common','--exclude-regex','^dit_b[0-9]+_','--exclude-regex','^dit_(norm_out|proj_out)_out')) -join "~"); if ($LASTEXITCODE -ne 0) { "STOP s1 compare" | Add-Content $st; exit 1 }
"PHASE01 DONE" | Add-Content $st
