. E:\Develop\dollama-runs\anima-a2\a22\diag\envset.ps1
Set-Location E:\Develop\Projects\dollama
py -m mesonbuild.mesonmain test -C build --print-errorlogs
exit $LASTEXITCODE
