Set-Location E:\Develop\Projects\dollama
foreach ($k in 'SLIM','SLIM_U','RULER','RULER_U','NFLOOR','NFLOOR_U','GOLDEN','BRANCH_OUT') { Remove-Item "Env:DOLLAMA_ANIMA_$k" -ErrorAction SilentlyContinue }
$env:PYTHONUTF8='1'
$env:DOLLAMA_ANIMA_WEIGHTS='E:\Develop\Projects\dollama\models\anima\split_files\diffusion_models\anima-base-v1.0.safetensors'
py -m mesonbuild.mesonmain test -C build anima_block_parity -v
exit $LASTEXITCODE
