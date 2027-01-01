param([Parameter(Mandatory=$true)][string]$FrozenDll,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='clang++',[string]$Python='python',[string]$CudaInclude='')
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Output){throw 'fresh output required'}
New-Item -ItemType Directory $Output|Out-Null;$Output=(Resolve-Path $Output).Path
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$env:CUDA_VISIBLE_DEVICES='-1'
Copy-Item $FrozenDll "$Output/blood_m193.dll"
function ck {if($LASTEXITCODE){throw "command failed $LASTEXITCODE"}}
& $Python "$PSScriptRoot/extract-mf65-v2-consumer.py" $root "$Output/mf65_actual.inc";ck
$flags=@('-std=c++20','-O1','-D_CRT_SECURE_NO_WARNINGS','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN',"-I$root/include","-I$root/src","-I$Output")
$src=@("$PSScriptRoot/mf65_v2_actual_consumer.cpp","$root/src/core/mf65_ernie55_session_init_card_host.cpp")
foreach($mode in @('ON','OFF','ZERO')){
    [string[]]$defs=@()
    if($mode -eq 'ON'){$defs=@('-DBLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST=1','-DBLOOD_MF60_ERNIE55_SESSION_HOST=1')}
    elseif($mode -eq 'ZERO'){$defs=@('-DBLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST=0')}
    & $Clang @flags @defs @src -o "$Output/test-$mode.exe";ck
    $arg=if($mode -eq 'ON'){'real'}else{'compile'}
    & "$Output/test-$mode.exe" $arg;ck
    if($CudaInclude){
        foreach($file in @("$root/src/models/ernie55/session.cpp","$root/src/models/ernie55/adapter.cpp","$root/src/core/mf65_ernie55_session_init_card_host.cpp")){
            & $Clang -fsyntax-only @flags @defs -DBASALT_CUDA_CC=120 "-I$CudaInclude" "-I$CudaInclude/cccl" $file;ck
        }
    }
}
foreach($dir in @('fault','missing')){
    New-Item -ItemType Directory "$Output/$dir"|Out-Null
    Copy-Item "$Output/test-ON.exe" "$Output/$dir/test.exe"
}
Copy-Item $FrozenDll "$Output/fault/real_m193.dll"
& $Clang -std=c++20 -shared "$PSScriptRoot/mf65_v2_fault_shim.cpp" -o "$Output/fault/blood_m193.dll";ck
foreach($mode in @('abi','rc','native','thread','trap','cdtrap','no_write','short','marker','first','second','third')){
    $env:MF65_TEST_FAULT=$mode
    & "$Output/fault/test.exe" fault|ForEach-Object{"$mode $_"};ck
}
& "$Output/missing/test.exe" missing;ck
