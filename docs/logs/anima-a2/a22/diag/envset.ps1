$R='E:\Develop\Projects\dollama\models\anima'; $U='E:\Develop\dollama-runs\anima-a2\a22\u1'
$env:PYTHONUTF8='1'
$env:DOLLAMA_ANIMA_WEIGHTS="$R\split_files\diffusion_models\anima-base-v1.0.safetensors"
$env:DOLLAMA_ANIMA_SLIM="$R\golden_a2_slim"
$env:DOLLAMA_ANIMA_SLIM_U="$R\golden_a2_slim\uncond"
$env:DOLLAMA_ANIMA_RULER="$U\ruler_cond\ruler.json"
$env:DOLLAMA_ANIMA_RULER_U="$U\ruler_uncond\ruler.json"
$env:DOLLAMA_ANIMA_NFLOOR="$U\nfloor_cond.json"
$env:DOLLAMA_ANIMA_NFLOOR_U="$U\nfloor_uncond.json"
$env:DOLLAMA_ANIMA_GOLDEN="$R\golden\anima_io.safetensors"
Remove-Item Env:DOLLAMA_ANIMA_BRANCH_OUT -ErrorAction SilentlyContinue
foreach ($k in 'WEIGHTS','SLIM','SLIM_U','RULER','RULER_U','NFLOOR','NFLOOR_U','GOLDEN') { $v=(Get-Item "Env:DOLLAMA_ANIMA_$k").Value; "$k exists=$(Test-Path $v)" }
