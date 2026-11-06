param([string]$Name,[string]$Script,[string]$Exe='test_anima_block_parity')
$h='E:\Develop\dollama-runs\anima-a2\a22\diag'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="pwsh -NoProfile -File $h\h2wrap.ps1 -Name $Name -Script $h\$Script -ExeNames $Exe"; CurrentDirectory='E:\Develop\Projects\dollama'}
"pid=$($r.ProcessId) rv=$($r.ReturnValue)"
