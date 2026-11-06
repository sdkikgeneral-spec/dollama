Remove-Item E:\Develop\dollama-runs\GPU_BUSY.txt -ErrorAction SilentlyContinue
"busy_exists=$(Test-Path E:\Develop\dollama-runs\GPU_BUSY.txt)"
Set-Location E:\Develop\Projects\dollama
"HEAD=$(git rev-parse HEAD) porcelain=[$(git status --porcelain)]"
