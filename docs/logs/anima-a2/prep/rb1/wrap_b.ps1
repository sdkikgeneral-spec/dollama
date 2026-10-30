$ErrorActionPreference = "Continue"
$g = "E:\Develop\dollama-runs\anima-a2\prep\rb1"
Set-Location E:\Develop\Projects\dollama
function Hdr($f) { "HEAD=$(git rev-parse --short HEAD)`nporcelain=[$(git status --porcelain)]`ndate=$(Get-Date -Format o)`nhost=$(hostname)" | Set-Content $f }
$env:PYTHONUTF8 = "1"
$gold = "E:\Develop\Projects\dollama\models\anima\golden\anima_io.safetensors"
$w = "E:\Develop\Projects\dollama\models\anima\split_files\diffusion_models\anima-base-v1.0.safetensors"
$env:DOLLAMA_ANIMA_GOLDEN = $gold; $env:DOLLAMA_ANIMA_WEIGHTS = $w
$m = "py -m mesonbuild.mesonmain"
Hdr "$g\meson_test_all.log"; $t=Get-Date; py -m mesonbuild.mesonmain test -C build --print-errorlogs *>> "$g\meson_test_all.log"; "exit=$LASTEXITCODE elapsed_s=$(((Get-Date)-$t).TotalSeconds)" | Add-Content "$g\meson_test_all.log"
foreach ($n in "anima_bf16","anima_dit_names","anima_weights","anima_te","anima_rope") {
  $f = "$g\single_$n.log"; Hdr $f; $t=Get-Date
  py -m mesonbuild.mesonmain test -C build $n -v *>> $f
  "exit=$LASTEXITCODE elapsed_s=$(((Get-Date)-$t).TotalSeconds)" | Add-Content $f
}
$env:DOLLAMA_ANIMA_WEIGHTS = "E:\nonexistent\x.safetensors"
foreach ($n in "anima_bf16","anima_weights") {
  $f = "$g\neg_$n.log"; Hdr $f
  py -m mesonbuild.mesonmain test -C build $n -v *>> $f
  "exit=$LASTEXITCODE" | Add-Content $f
}
$env:DOLLAMA_ANIMA_WEIGHTS = $w
"DONE" | Set-Content "$g\B_DONE"
