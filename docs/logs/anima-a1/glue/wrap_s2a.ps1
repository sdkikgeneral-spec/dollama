$ErrorActionPreference = "Continue"
$g = "E:\Develop\dollama-runs\anima-a1\glue"
Set-Location E:\Develop\Projects\dollama
$log = "$g\s2a_tokenize_probe.log"
"HEAD=$(git rev-parse --short HEAD)`nporcelain=[$(git status --porcelain)]`ndate=$(Get-Date -Format o)`nhost=$(hostname)" | Set-Content $log
& models\anima\.venv\Scripts\python.exe "$g\dollma_s2a_tokenize_probe.py" *>> $log
"exit=$LASTEXITCODE" | Add-Content $log
# 版情報: PATH 上の py 3.14
"--- py 3.14 (PATH) ---" | Add-Content $log
py -3.14 -c "import sys,openvino,openvino_tokenizers;print(sys.executable);print(openvino.__version__, openvino_tokenizers.__version__)" *>> $log
