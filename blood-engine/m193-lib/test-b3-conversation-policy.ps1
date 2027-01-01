param([Parameter(Mandatory=$true)][string]$FrozenDll,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='clang++',[string]$Python='python')
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Output){throw 'fresh output required'}
New-Item -ItemType Directory $Output|Out-Null;$Output=(Resolve-Path $Output).Path
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$env:CUDA_VISIBLE_DEVICES='-1'
Copy-Item $FrozenDll "$Output/blood_m193.dll"
$flags=@('-std=c++20','-O1','-D_CRT_SECURE_NO_WARNINGS','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN','-DBLOOD_B3_CONVERSATION_POLICY=1',"-I$root/include","-I$root/src","-I$root/tests/core")
$common=@('src/core/b3_conversation_policy.cpp','src/platform/memory.cpp','src/platform/memory_advise.cpp','src/platform/memory_available.cpp','src/platform/system.cpp','src/platform/file.cpp','src/platform/log.cpp','src/platform/process.cpp')|ForEach-Object{"$root/$_"}
$cache=@('src/core/conversation_cache.cpp','src/core/conversation_buffer.cpp','src/core/conversation_pool.cpp','src/core/conversation_prefault.cpp','src/core/m228_blood_pool.cpp','tests/core/conversation_cache_test.cpp','tests/core/conversation_cache_slots_test.cpp')|ForEach-Object{"$root/$_"}
$libs=@('-ladvapi32','-ldxgi','-luser32','-ldwmapi')
function ck {if($LASTEXITCODE){throw "command failed $LASTEXITCODE"}}
& $Clang @flags @common @cache "$PSScriptRoot/b3_conversation_cache_driver.cpp" @libs -o "$Output/cache.exe";ck
& $Clang @flags @common "$root/src/core/conversation_memory.cpp" "$root/tests/core/conversation_memory_test.cpp" @libs -o "$Output/memory.exe";ck
& $Clang @flags @common "$root/src/core/conversation_memory.cpp" "$PSScriptRoot/b3_conversation_admission_driver.cpp" @libs -o "$Output/admission.exe";ck
function run-count($exe,$want){
    $out=& $exe;ck;$out|Write-Output
    $m=($out | Select-String 'calls=(\d+)'|Select-Object -Last 1)
    if(!$m){throw 'missing call proof'}
    $n=[uint64]$m.Matches[0].Groups[1].Value
    if(($want -and $n -eq 0) -or (!$want -and $n -ne 0)){throw 'call proof mismatch'}
}
foreach($v in '0','1'){
    $env:BLOOD_B3_CONVERSATION_POLICY=$v
    run-count "$Output/cache.exe" ($v -eq '1')
    & "$Output/memory.exe";ck
    run-count "$Output/admission.exe" ($v -eq '1')
}
foreach($dir in 'missing','invalid'){New-Item -ItemType Directory "$Output/$dir"|Out-Null;Copy-Item "$Output/cache.exe","$Output/admission.exe" "$Output/$dir/"}
& $Clang -std=c++20 -shared -D_CRT_SECURE_NO_WARNINGS "$PSScriptRoot/b3_conversation_invalid_plan_fixture.cpp" -o "$Output/invalid/blood_m193.dll";ck
$env:BLOOD_B3_CONVERSATION_POLICY='1'
run-count "$Output/missing/cache.exe" $false;run-count "$Output/missing/admission.exe" $false
foreach($v in 'version','result'){$env:B3_CONV_TEST_MODE=$v;run-count "$Output/invalid/cache.exe" $false;run-count "$Output/invalid/admission.exe" $false}
& $Python "$PSScriptRoot/test-b3-conversation-policy.py" $FrozenDll;ck
