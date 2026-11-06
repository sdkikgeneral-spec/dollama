Set-Location E:\Develop\Projects\dollama
py -m mesonbuild.mesonmain test -C build quality_scorer scheduler -v --no-rebuild
exit $LASTEXITCODE
