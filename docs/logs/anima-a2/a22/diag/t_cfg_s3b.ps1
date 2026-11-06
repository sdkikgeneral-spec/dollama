Set-Location E:\Develop\Projects\dollama
py -m mesonbuild.mesonmain test -C build anima_block_config -v --no-rebuild
exit $LASTEXITCODE
