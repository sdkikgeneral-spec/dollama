. E:\Develop\dollama-runs\anima-a2\a22\diag\envset.ps1
$env:DOLLAMA_A22_DUMP_DIR='E:\Develop\dollama-runs\anima-a2\a22\diag\dump\'
Set-Location E:\Develop\Projects\dollama
# 単独実行: meson の timeout を外す (--timeout-multiplier 0 は無期限)
py -m mesonbuild.mesonmain test -C build anima_block_parity -v --no-rebuild --timeout-multiplier 0
exit $LASTEXITCODE
