$ErrorActionPreference = "Continue"
$g = "E:\Develop\dollama-runs\anima-a1\glue"
Set-Location E:\Develop\Projects\dollama
function Hdr($f) { "HEAD=$(git rev-parse --short HEAD)`nporcelain=[$(git status --porcelain)]`ndate=$(Get-Date -Format o)`nhost=$(hostname)" | Set-Content $f }
$env:DOLLAMA_ANIMA_GOLDEN = "E:\Develop\Projects\dollama\models\anima\golden\anima_io.safetensors"
Hdr "$g\s2_test_anima_te_v.log"; py -m mesonbuild.mesonmain test -C build anima_te -v *>> "$g\s2_test_anima_te_v.log"; "exit=$LASTEXITCODE" | Add-Content "$g\s2_test_anima_te_v.log"
Hdr "$g\s2_test_text_conditioner_v.log"; py -m mesonbuild.mesonmain test -C build text_conditioner -v *>> "$g\s2_test_text_conditioner_v.log"; "exit=$LASTEXITCODE" | Add-Content "$g\s2_test_text_conditioner_v.log"
Hdr "$g\s2_test_txt2img_v.log"; py -m mesonbuild.mesonmain test -C build txt2img -v *>> "$g\s2_test_txt2img_v.log"; "exit=$LASTEXITCODE" | Add-Content "$g\s2_test_txt2img_v.log"
$env:DOLLAMA_ANIMA_GOLDEN = "E:\nonexistent\anima_io.safetensors"
Hdr "$g\s2_test_anima_te_missing_golden.log"; py -m mesonbuild.mesonmain test -C build anima_te -v *>> "$g\s2_test_anima_te_missing_golden.log"; "exit=$LASTEXITCODE" | Add-Content "$g\s2_test_anima_te_missing_golden.log"
Remove-Item Env:\DOLLAMA_ANIMA_GOLDEN
"DONE" | Set-Content "$g\S2B_DONE"
