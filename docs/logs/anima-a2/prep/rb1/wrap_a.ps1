$ErrorActionPreference = "Continue"
$g = "E:\Develop\dollama-runs\anima-a2\prep\rb1"
Set-Location E:\Develop\Projects\dollama
function Hdr($f) { "HEAD=$(git rev-parse --short HEAD)`nporcelain=[$(git status --porcelain)]`ndate=$(Get-Date -Format o)`nhost=$(hostname)" | Set-Content $f }
Hdr "$g\reconfigure.log"; py -m mesonbuild.mesonmain setup --reconfigure build *>> "$g\reconfigure.log"; "exit=$LASTEXITCODE" | Add-Content "$g\reconfigure.log"
Hdr "$g\compile.log"; py -m mesonbuild.mesonmain compile -C build *>> "$g\compile.log"; "exit=$LASTEXITCODE" | Add-Content "$g\compile.log"
"DONE" | Set-Content "$g\A_DONE"
