. E:\Develop\dollama-runs\anima-a2\a22\diag\envset.ps1
$env:DOLLAMA_A22_DUMP_DIR='E:\Develop\dollama-runs\anima-a2\a22\diag\dump2\'
Set-Location E:\Develop\Projects\dollama
py -m mesonbuild.mesonmain test -C build anima_block_parity -v --no-rebuild --timeout-multiplier 0
exit $LASTEXITCODE
