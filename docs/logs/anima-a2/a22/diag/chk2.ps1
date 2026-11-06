$d='E:\Develop\dollama-runs\anima-a2\a22\diag\dump'
$f=Get-ChildItem $d -Recurse -File
"files=$($f.Count) total_bytes=$(($f|Measure-Object Length -Sum).Sum)"
Test-Path "$d\index.json"
