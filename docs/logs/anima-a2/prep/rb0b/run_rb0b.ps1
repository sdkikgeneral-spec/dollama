$ErrorActionPreference = 'Continue'
$repo = 'E:\Develop\Projects\dollama'
$out  = 'E:\Develop\dollama-runs\anima-a2\prep\rb0b'
New-Item -ItemType Directory -Force $out | Out-Null
Set-Location $repo
function Hdr($f) {
    $h = (git rev-parse --short HEAD)
    $p = (git status --porcelain) -join "`n"
    "HEAD=$h`nporcelain=[$p]`ndate=$(Get-Date -Format o)`nhost=$env:COMPUTERNAME" | Out-File -Encoding utf8 $f
}
$mes = 'py -m mesonbuild.mesonmain'
Hdr "$out\compile.log"
& py -m mesonbuild.mesonmain compile -C build 2>&1 | Out-File -Append -Encoding utf8 "$out\compile.log"
"compile exit=$LASTEXITCODE" | Out-File -Append -Encoding utf8 "$out\compile.log"
Hdr "$out\meson_test.log"
& py -m mesonbuild.mesonmain test -C build 2>&1 | Out-File -Append -Encoding utf8 "$out\meson_test.log"
"meson test exit=$LASTEXITCODE" | Out-File -Append -Encoding utf8 "$out\meson_test.log"
Copy-Item build\meson-logs\testlog.txt "$out\testlog.txt"
foreach ($t in 'ln_modulate','gated_residual_add') {
    Hdr "$out\solo_$t.log"
    & ".\build\src\test_$t.exe" 2>&1 | Out-File -Append -Encoding utf8 "$out\solo_$t.log"
    "exit=$LASTEXITCODE" | Out-File -Append -Encoding utf8 "$out\solo_$t.log"
}
Hdr "$out\k6_ok.log"
$env:DOLLAMA_ANIMA_GOLDEN = 'E:\Develop\Projects\dollama\models\anima\golden\anima_io.safetensors'
& .\build\src\test_anima_rope.exe 2>&1 | Out-File -Append -Encoding utf8 "$out\k6_ok.log"
"exit=$LASTEXITCODE" | Out-File -Append -Encoding utf8 "$out\k6_ok.log"
Hdr "$out\k6_missing.log"
$env:DOLLAMA_ANIMA_GOLDEN = 'E:\Develop\Projects\dollama\models\anima\golden\nonexistent.safetensors'
& .\build\src\test_anima_rope.exe 2>&1 | Out-File -Append -Encoding utf8 "$out\k6_missing.log"
"exit=$LASTEXITCODE" | Out-File -Append -Encoding utf8 "$out\k6_missing.log"
Remove-Item Env:DOLLAMA_ANIMA_GOLDEN
"done" | Out-File -Encoding utf8 "$out\DONE"
