$g = "E:\Develop\dollama-runs\anima-a1\glue"
Set-Location E:\Develop\Projects\dollama
function Hdr($f) { "HEAD=$(git rev-parse --short HEAD)`nporcelain=[$(git status --porcelain)]`ndate=$(Get-Date -Format o)`nhost=$(hostname)" | Set-Content $f }
Move-Item -Force "$g\s2_test_txt2img_v.log" "$g\s2_test_txt2img_v_cp932_crash.log"
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
Hdr "$g\s2_test_txt2img_v.log"; py -m mesonbuild.mesonmain test -C build txt2img -v *>> "$g\s2_test_txt2img_v.log"; "exit=$LASTEXITCODE" | Add-Content "$g\s2_test_txt2img_v.log"
"DONE" | Set-Content "$g\S2C_DONE"
