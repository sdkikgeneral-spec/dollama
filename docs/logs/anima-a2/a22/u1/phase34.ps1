$w = 'E:\Develop\dollama-runs\anima-a2\a22\u1\runlog.ps1'
$u1 = 'E:\Develop\dollama-runs\anima-a2\a22\u1'
$st = "$u1\status.txt"
$wt = 'models/anima/split_files/diffusion_models/anima-base-v1.0.safetensors'
$nm = 'docs/logs/anima-a2/prep/p2/anima_name_map.json'
function J($n, $a) { & pwsh -NoProfile -File $w -Name $n -ArgvStr ($a -join '~'); return $LASTEXITCODE }
$env:DOLLAMA_REQUIRE_DIFFUSERS = '1'
$r = J 's3_pytest' @('-m','pytest','scripts/tests/test_dollma_anima_block_sim.py','-q'); if ($r -ne 0) { "STOP s3 pytest exit=$r" | Add-Content $st; exit 1 }
Remove-Item Env:\DOLLAMA_REQUIRE_DIFFUSERS
$r = J 's3_sim_uncond' @('scripts/dollma_anima_block_sim.py','--golden','models/anima/golden_a2u/anima_io.safetensors','--weights',$wt,'--name-map',$nm,'--ruler-json',"$u1\ruler_uncond\ruler.json",'--meta','models/anima/golden_a2u/anima_golden_meta.json','--out-dir',"$u1\sim_uncond",'--export-slim','models/anima/golden_a2_slim/uncond'); if ($r -ne 0) { "STOP s3 sim exit=$r" | Add-Content $st; exit 1 }
"PHASE3 DONE" | Add-Content $st
$r = J 's4_nfloor_cond' @('scripts/dollma_anima_block_sim.py','--nfloor-only','--nfloor-out',"$u1\nfloor_cond.json",'--golden','models/anima/golden_a2/anima_io.safetensors','--weights',$wt,'--name-map',$nm,'--ruler-json',"$u1\ruler_cond\ruler.json",'--meta','models/anima/golden_a2/anima_golden_meta.json','--out-dir',"$u1\nf_cond"); if ($r -ne 0) { "STOP s4 nfloor_cond exit=$r" | Add-Content $st; exit 1 }
$r = J 's4_nfloor_uncond' @('scripts/dollma_anima_block_sim.py','--nfloor-only','--nfloor-out',"$u1\nfloor_uncond.json",'--golden','models/anima/golden_a2u/anima_io.safetensors','--weights',$wt,'--name-map',$nm,'--ruler-json',"$u1\ruler_uncond\ruler.json",'--meta','models/anima/golden_a2u/anima_golden_meta.json','--out-dir',"$u1\nf_uncond"); if ($r -ne 0) { "STOP s4 nfloor_uncond exit=$r" | Add-Content $st; exit 1 }
"PHASE34 DONE" | Add-Content $st
