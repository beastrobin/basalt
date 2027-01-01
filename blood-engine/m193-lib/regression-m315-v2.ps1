param([Parameter(Mandatory=$true)][string]$FrozenDll,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='clang++',[string]$Python='python',[string]$CudaInclude='')
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Output){throw 'fresh output required'}
New-Item -ItemType Directory $Output|Out-Null;$Output=(Resolve-Path $Output).Path
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$env:CUDA_VISIBLE_DEVICES='-1'
Copy-Item $FrozenDll "$Output/blood_m193.dll"
function ck {if($LASTEXITCODE){throw "command failed $LASTEXITCODE"}}
& $Python "$PSScriptRoot/extract-m315-stock-owner.py" $root "$Output/m315_actual.inc";ck
$flags=@('-std=c++20','-O1','-D_CRT_SECURE_NO_WARNINGS','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN',"-I$root/include","-I$root/src","-I$Output")
$src=@("$PSScriptRoot/m315_v2_actual_owner.cpp","$root/src/core/m315_blood_direct_load.cpp")
foreach($mode in @('ON','OFF','ZERO')){
    [string[]]$defs=@()
    if($mode -eq 'ON'){$defs=@('-DBLOOD_M315_DIRECT_LOAD=1')}
    elseif($mode -eq 'ZERO'){$defs=@('-DBLOOD_M315_DIRECT_LOAD=0')}
    & $Clang @flags @defs @src -o "$Output/test-$mode.exe";ck
    $arg=if($mode -eq 'ON'){'real'}else{'compile'}
    & "$Output/test-$mode.exe" $arg;ck
    if($CudaInclude){
        foreach($file in @("$root/src/core/expert_tier_direct.cpp","$root/src/core/m315_blood_direct_load.cpp")){
            & $Clang -fsyntax-only @flags @defs -DBASALT_CUDA_CC=120 "-I$CudaInclude" "-I$CudaInclude/cccl" $file;ck
        }
    }
}
foreach($dir in @('fault','missing')){
    New-Item -ItemType Directory "$Output/$dir"|Out-Null
    Copy-Item "$Output/test-ON.exe" "$Output/$dir/test.exe"
}
Copy-Item $FrozenDll "$Output/fault/real_m193.dll"
& $Clang -std=c++20 -shared "$PSScriptRoot/m315_v2_fault_shim.cpp" -o "$Output/fault/blood_m193.dll";ck
foreach($mode in @('abi','rc','native','thread','enter_native','leave_native','trap','cdtrap','late_trap','late_cdtrap','empty','partial','marker','order_count','order_index','order_dup','order_tail','stage_ss','stage_next','stage_skip','stage_span','stage_padded','stage_fits','stage_admit')){
    $env:M315_TEST_FAULT=$mode
    & "$Output/fault/test.exe" $mode;ck
}
& "$Output/missing/test.exe" missing;ck
