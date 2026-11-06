$f='E:\Develop\dollama-runs\GPU_BUSY.txt'
if (Test-Path $f) { 'EXISTS'; Get-Content $f; exit 2 }
"gpu-benchmarker (dev-machine session): A2-2 diag S3b parity single / start $(Get-Date -Format o)" | Set-Content $f
"created=$(Test-Path $f)"; Get-Content $f
$d='E:\Develop\dollama-runs\anima-a2\a22\diag\dump2'
if (Test-Path $d) { "dump2 EXISTS count=$((Get-ChildItem $d | Measure-Object).Count)" } else { New-Item -ItemType Directory -Force $d | Out-Null; "dump2 created empty" }
