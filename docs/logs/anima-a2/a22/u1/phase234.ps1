# U1 手順 2 (CPU)。ゲート外れで止める。
$w = 'E:\Develop\dollama-runs\anima-a2\a22\u1\runlog.ps1'
$u1 = 'E:\Develop\dollama-runs\anima-a2\a22\u1'
$st = "$u1\status.txt"
function J($n, $a) { & pwsh -NoProfile -File $w -Name $n -ArgvStr ($a -join '~'); return $LASTEXITCODE }
$gc = 'models\anima\golden_a2\anima_io.safetensors'
$gu = 'models\anima\golden_a2u\anima_io.safetensors'
$r = J 's2_ruler_cond' @('scripts/dollma_anima_a2_ruler.py','--golden',$gc,'--meta','models\anima\golden_a2\anima_golden_meta.json','--out-dir',"$u1\ruler_cond",'--overwrite','--compare-with','docs/logs/anima-a2/prep/p1/ruler.json'); if ($r -ne 0) { "STOP s2 ruler_cond exit=$r" | Add-Content $st; exit 1 }
$r = J 's2_ruler_uncond' @('scripts/dollma_anima_a2_ruler.py','--golden',$gu,'--meta','models\anima\golden_a2u\anima_golden_meta.json','--out-dir',"$u1\ruler_uncond"); if ($r -ne 0) { "STOP s2 ruler_uncond exit=$r" | Add-Content $st; exit 1 }
"PHASE2 DONE" | Add-Content $st
