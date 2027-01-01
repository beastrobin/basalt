param([Parameter(Mandatory=$true)][string]$FrozenDll,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='clang++',[string]$Python='python',[string]$CudaInclude='')
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Output){throw 'fresh output directory required'}
New-Item -ItemType Directory $Output|Out-Null
$Output=(Resolve-Path $Output).Path
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$env:CUDA_VISIBLE_DEVICES='-1'
Copy-Item -LiteralPath $FrozenDll "$Output/blood_m193.dll"
function ck {if($LASTEXITCODE){throw "command failed $LASTEXITCODE"}}
& $Python "$PSScriptRoot/extract_glm_forward_state.py" $root "$Output/glm_forward_state_actual.inc";ck
$flags=@('-std=c++20','-O1','-D_CRT_SECURE_NO_WARNINGS','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN',"-I$root/include","-I$root/src","-I$Output")
$src=@("$PSScriptRoot/glm_forward_state_actual_consumer.cpp","$root/src/core/glm_forward_state.cpp")
foreach($mode in @('ON','OFF','ZERO')){
    [string[]]$defs=@()
    if($mode -eq 'ON'){$defs=@('-DBLOOD_GLM_FORWARD_STATE=1')}
    elseif($mode -eq 'ZERO'){$defs=@('-DBLOOD_GLM_FORWARD_STATE=0')}
    & $Clang @flags @defs @src -o "$Output/test-$mode.exe";ck
    $arg=if($mode -eq 'ON'){'real'}else{'fallback'}
    & "$Output/test-$mode.exe" $arg;ck
    if($mode -eq 'ON'){& "$Output/test-ON.exe" off;ck}
    if($CudaInclude){
        foreach($f in @('models/glm5next/forward.cpp','core/glm_forward_state.cpp')){
            & $Clang -fsyntax-only @flags @defs -DBASALT_CUDA_CC=120 -DBLOOD_MF25_GLM5NEXT_FORWARD_HOST=1 -DBLOOD_MF67_69_GLM_HOST=1 "-I$CudaInclude" "-I$CudaInclude/cccl" "$root/src/$f";ck
            "$mode $f syntax PASS"
        }
    }
}
foreach($dir in @('fault','missing')){
    New-Item -ItemType Directory "$Output/$dir"|Out-Null
    Copy-Item "$Output/test-ON.exe" "$Output/$dir/test.exe"
}
Copy-Item -LiteralPath $FrozenDll "$Output/fault/real_m193.dll"
& $Clang -std=c++20 -shared "$PSScriptRoot/glm_forward_state_fault.cpp" -o "$Output/fault/blood_m193.dll";ck
foreach($mode in @('abi','rc','native','thread','enter_native','leave_native','trap','cdtrap','late','short','marker','action','state','bytes','aux')){
    $env:GLM_STATE_FAULT=$mode
    & "$Output/fault/test.exe" fallback|ForEach-Object{"$mode $_"};ck
}
Remove-Item Env:GLM_STATE_FAULT -ErrorAction SilentlyContinue
& "$Output/missing/test.exe" fallback;ck
& $Python "$PSScriptRoot/glm_forward_state_raw.py" "$Output/blood_m193.dll";ck
