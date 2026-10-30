$ErrorActionPreference = "Continue"
$g = "E:\Develop\dollama-runs\anima-a1\glue"
Set-Location E:\Develop\Projects\dollama
function Hdr($f) { "HEAD=$(git rev-parse --short HEAD)`nporcelain=[$(git status --porcelain)]`ndate=$(Get-Date -Format o)`nhost=$(hostname)" | Set-Content $f }
$gold = "E:\Develop\Projects\dollama\models\anima\golden\anima_io.safetensors"
Hdr "$g\s2_reconfigure.log"; py -m mesonbuild.mesonmain setup --reconfigure build *>> "$g\s2_reconfigure.log"; "exit=$LASTEXITCODE" | Add-Content "$g\s2_reconfigure.log"
Hdr "$g\s2_compile.log"; py -m mesonbuild.mesonmain compile -C build *>> "$g\s2_compile.log"; "exit=$LASTEXITCODE" | Add-Content "$g\s2_compile.log"
$env:DOLLAMA_ANIMA_GOLDEN = $gold
Hdr "$g\s2_meson_test.log"; py -m mesonbuild.mesonmain test -C build --print-errorlogs *>> "$g\s2_meson_test.log"; "exit=$LASTEXITCODE" | Add-Content "$g\s2_meson_test.log"
Hdr "$g\s2_test_anima_te_v.log"; py -m mesonbuild.mesonmain test -C build test_anima_te -v *>> "$g\s2_test_anima_te_v.log"; "exit=$LASTEXITCODE" | Add-Content "$g\s2_test_anima_te_v.log"
$env:DOLLAMA_ANIMA_GOLDEN = "E:\nonexistent\anima_io.safetensors"
Hdr "$g\s2_test_anima_te_missing_golden.log"; py -m mesonbuild.mesonmain test -C build test_anima_te -v *>> "$g\s2_test_anima_te_missing_golden.log"; "exit=$LASTEXITCODE" | Add-Content "$g\s2_test_anima_te_missing_golden.log"
Remove-Item Env:\DOLLAMA_ANIMA_GOLDEN
"DONE" | Set-Content "$g\S2_DONE"
