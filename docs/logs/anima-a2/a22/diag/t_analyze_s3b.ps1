$R='E:\Develop\Projects\dollama\models\anima'; $H='E:\Develop\dollama-runs\anima-a2\a22\diag'
Set-Location E:\Develop\Projects\dollama
$env:PYTHONUTF8='1'
py scripts\dollma_anima_a22_dump_analyze.py --dump-dir $H\dump2 --slim "$R\golden_a2_slim" --slim-u "$R\golden_a2_slim\uncond" --golden "$R\golden\anima_io.safetensors" --out-json $H\s3b_dump_analyze.json --out-txt $H\s3b_dump_analyze.txt
exit $LASTEXITCODE
