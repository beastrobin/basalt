param([Parameter(Mandatory=$true)][string]$FrozenDll,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='clang++',[string]$Python='python',[string]$CudaInclude='')
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Output){throw 'fresh output required'}
New-Item -ItemType Directory $Output|Out-Null;$Output=(Resolve-Path $Output).Path
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$env:CUDA_VISIBLE_DEVICES='-1'
Copy-Item $FrozenDll "$Output/blood_m193.dll"
function ck {if($LASTEXITCODE){throw "command failed $LASTEXITCODE"}}
& $Python "$PSScriptRoot/extract_glm_host_bounds.py" $root "$Output/glm_bounds_actual.inc";ck
$flags=@('-std=c++20','-O1','-D_CRT_SECURE_NO_WARNINGS','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN',"-I$root/include","-I$root/src","-I$Output")
$src=@("$PSScriptRoot/glm_host_bounds_consumer.cpp","$root/src/core/mf67_69_glm_host.cpp")
foreach($mode in @('ON','OFF','ZERO')){
    [string[]]$defs=@()
    if($mode -eq 'ON'){$defs=@('-DBLOOD_MF67_69_GLM_HOST=1')}
    elseif($mode -eq 'ZERO'){$defs=@('-DBLOOD_MF67_69_GLM_HOST=0')}
    & $Clang @flags @defs @src -o "$Output/test-$mode.exe";ck
    $arg=if($mode -eq 'ON'){'real'}else{'fallback'}
    & "$Output/test-$mode.exe" $arg;ck
    if($CudaInclude){
        foreach($f in @('models/glm5next/pack.cpp','models/glm5next/forward.cpp','models/glm5next/session.cpp','models/glm5next/adapter.cpp')){
            & $Clang -fsyntax-only @flags @defs -DBASALT_CUDA_CC=120 "-I$CudaInclude" "-I$CudaInclude/cccl" "$root/src/$f";ck
            "$mode $f syntax PASS"
        }
    }
}
New-Item -ItemType Directory "$Output/missing"|Out-Null
Copy-Item "$Output/test-ON.exe" "$Output/missing/test.exe"
& "$Output/missing/test.exe" fallback;ck
$mf25src=@($src)+@("$root/src/core/mf25_glm5next_forward_host.cpp")
& $Clang @flags -DBLOOD_MF67_69_GLM_HOST=1 -DBLOOD_MF25_GLM5NEXT_FORWARD_HOST=1 @mf25src -o "$Output/test-mf25.exe";ck
& "$Output/test-mf25.exe" mf25;ck
if($CudaInclude){
    & $Clang -fsyntax-only @flags -DBLOOD_MF67_69_GLM_HOST=1 -DBLOOD_MF57_GLM5NEXT_PACK_HOST=1 -DBASALT_CUDA_CC=120 "-I$CudaInclude" "-I$CudaInclude/cccl" "$root/src/models/glm5next/pack.cpp";ck
    'ON pack+MF57 syntax PASS'
    & $Clang -fsyntax-only @flags -DBLOOD_MF67_69_GLM_HOST=1 -DBLOOD_MF25_GLM5NEXT_FORWARD_HOST=1 -DBASALT_CUDA_CC=120 "-I$CudaInclude" "-I$CudaInclude/cccl" "$root/src/models/glm5next/forward.cpp";ck
    'ON forward+MF25 syntax PASS'
}
