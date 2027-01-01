param([Parameter(Mandatory=$true)][string]$FrozenDll,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='C:/Program Files/LLVM/bin/clang++.exe',[string]$CudaInclude='C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/include')
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$env:CUDA_VISIBLE_DEVICES='-1'
$macros=@('BLOOD_MF57_GLM5NEXT_PACK_HOST','BLOOD_MF58_GLM5NEXT_ADAPTER_HOST','BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST')
New-Item -ItemType Directory $Output -Force | Out-Null
$Output=(Resolve-Path $Output).Path
& python "$PSScriptRoot/extract-mf57-59-cpu-consumers.py" $root $Output
if($LASTEXITCODE){throw 'consumer extraction failed'}
$flags=@('-std=c++20','-O1','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN','-D_CRT_SECURE_NO_WARNINGS',"-I$root/include","-I$root/src","-I$Output","-I$CudaInclude","-I$CudaInclude/cccl",'-DBASALT_CUDA_CC=120')
$files=@("$PSScriptRoot/mf57_59_safety_cpu.cpp","$Output/mf59_prompt_consumer.cpp","$Output/exact_metadata.cpp","$root/src/core/mf57_glm5next_pack_host.cpp","$root/src/core/mf58_glm5next_adapter_host.cpp","$root/src/core/mf59_glm5next_prompt_moe_host.cpp")
foreach($mode in @('real','fake','missing','noversion','wrongversion','zeroversion','off','zero')){New-Item -ItemType Directory "$Output/$mode" -Force|Out-Null}
Copy-Item $FrozenDll "$Output/real/blood_m193.dll" -Force
foreach($kind in @('ON','OFF','ZERO')){
 $defs=@();if($kind -eq 'ON'){$defs=@($macros|ForEach-Object{"-D$_=1"})};if($kind -eq 'ZERO'){$defs=@($macros|ForEach-Object{"-D$_=0"})}
 $mode=if($kind -eq 'ON'){'real'}else{$kind.ToLower()}
 & $Clang @flags @defs @files '-o' "$Output/$mode/test.exe"
 if($LASTEXITCODE){throw "compile $kind failed"}
 & "$Output/$mode/test.exe" $mode
 if($LASTEXITCODE){throw "run $mode failed"}
 foreach($p in @('pack.cpp','adapter.cpp','prompt_moe.cpp')){& $Clang @flags @defs '-fsyntax-only' "$root/src/models/glm5next/$p";if($LASTEXITCODE){throw "actual syntax $kind $p failed"};"ACTUAL_SYNTAX_OK $kind $p"}
}
foreach($mode in @('fake','missing','noversion','wrongversion','zeroversion')){
 Copy-Item "$Output/real/test.exe" "$Output/$mode/test.exe" -Force
 if($mode -ne 'missing'){
  $defs=@(switch($mode){'noversion'{@('-DTEST_NOVERSION')};'wrongversion'{@('-DTEST_WRONG')};'zeroversion'{@('-DTEST_ZERO')};default{@()}})
  & $Clang @flags @defs '-shared' "$PSScriptRoot/mf57_59_safety_fake.cpp" '-o' "$Output/$mode/blood_m193.dll"
  if($LASTEXITCODE){throw "fake build $mode failed"}
 }
 & "$Output/$mode/test.exe" $mode
 if($LASTEXITCODE){throw "run $mode failed"}
}

