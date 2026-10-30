. E:\Develop\dollama-runs\anima-a2\a22\h2\envset.ps1
Set-Location E:\Develop\Projects\dollama
py -m mesonbuild.mesonmain test -C build anima_block_parity -v
exit $LASTEXITCODE
