Set-Location E:\Develop\Projects\dollama
foreach ($k in 'WEIGHTS','SLIM','SLIM_U','RULER','RULER_U','NFLOOR','NFLOOR_U','GOLDEN','BRANCH_OUT') { Remove-Item "Env:DOLLAMA_ANIMA_$k" -ErrorAction SilentlyContinue }
$env:PYTHONUTF8='1'
py -m mesonbuild.mesonmain test -C build anima_block_parity -v
exit $LASTEXITCODE
