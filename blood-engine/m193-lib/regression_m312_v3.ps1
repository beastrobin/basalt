
param([Parameter(Mandatory=$true)][string]$FrozenDll,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='clang++',[string]$Python='python',[string]$CudaInclude='')
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Output){throw 'fresh output required'}
New-Item -ItemType Directory $Output|Out-Null;$Output=(Resolve-Path $Output).Path
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$env:CUDA_VISIBLE_DEVICES='-1'
Copy-Item $FrozenDll "$Output/blood_m193.dll"
function ck {if($LASTEXITCODE){throw "command failed $LASTEXITCODE"}}
& $Python "$PSScriptRoot/extract_m312_host.py" $root "$Output/m312_actual.inc";ck
$flags=@('-std=c++20','-O1','-D_CRT_SECURE_NO_WARNINGS','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN',"-I$root/include","-I$root/src","-I$Output")
$src=@("$PSScriptRoot/m312_v3_cpu_consumer.cpp","$root/src/core/m312_blood_expert_cache_admit.cpp")
foreach($mode in @('ON','OFF','ZERO')){
    [string[]]$defs=@()
    if($mode -eq 'ON'){$defs=@('-DBLOOD_M312_EXPERT_CACHE_ADMIT=1')}
    elseif($mode -eq 'ZERO'){$defs=@('-DBLOOD_M312_EXPERT_CACHE_ADMIT=0')}
    & $Clang @flags @defs @src -o "$Output/test-$mode.exe";ck
    $arg=if($mode -eq 'ON'){'real'}else{'compile'}
    & "$Output/test-$mode.exe" $arg;ck
    if($CudaInclude){
        foreach($file in @("$root/src/core/expert_cache.cpp","$root/src/core/m312_blood_expert_cache_admit.cpp")){
            & $Clang -fsyntax-only @flags @defs -DBLOOD_M309_EXPERT_CACHE=1 -DBASALT_CUDA_CC=120 "-I$CudaInclude" "-I$CudaInclude/cccl" $file;ck
        }
    }
}
foreach($dir in @('fault','missing')){
    New-Item -ItemType Directory "$Output/$dir"|Out-Null
    Copy-Item "$Output/test-ON.exe" "$Output/$dir/test.exe"
}
Copy-Item $FrozenDll "$Output/fault/real_m193.dll"
& $Clang -std=c++20 -shared "$PSScriptRoot/m312_v3_fault_shim.cpp" -o "$Output/fault/blood_m193.dll";ck
foreach($mode in @('abi','rc','native','thread','trap','marker','result','next','admitted','cursor','write','slot','partial')){
    $env:M312_TEST_FAULT=$mode
    $arg=if($mode -eq 'partial'){'partial'}else{'fault'}
    & "$Output/fault/test.exe" $arg|ForEach-Object{"$mode $_"};ck
}
& "$Output/missing/test.exe" missing;ck
