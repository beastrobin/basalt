param(
 [Parameter(Mandatory=$true)][string]$DllPath,
 [Parameter(Mandatory=$true)][string]$OutDir,
 [string]$Compiler='clang++',
 [string]$CudaInclude=''
)
$ErrorActionPreference='Stop'
$env:CUDA_VISIBLE_DEVICES='-1'
$root=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$dll=(Resolve-Path -LiteralPath $DllPath).Path
if(Test-Path -LiteralPath $OutDir){throw 'new output directory required'}
$main=New-Item -ItemType Directory -Path (Join-Path $OutDir tests) -Force
$fault=New-Item -ItemType Directory -Path (Join-Path $OutDir fault)
$missing=New-Item -ItemType Directory -Path (Join-Path $OutDir missing)
Copy-Item -LiteralPath $dll -Destination (Join-Path $main.FullName blood_m193.dll)
Copy-Item -LiteralPath $dll -Destination (Join-Path $fault.FullName slot_kv_real.dll)
$base=@('-std=c++20','-O1','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN','-D_CRT_SECURE_NO_WARNINGS',"-I$root/include","-I$root/src")
$src=@("$PSScriptRoot/sol_slot_kv_harness.cpp","$root/src/core/sol_slot_kv.cpp")
function RequireExit {if($LASTEXITCODE -ne 0){throw "command failed: $LASTEXITCODE"}}
$exe=Join-Path $main.FullName slot_kv.exe
& $Compiler @base '-DBLOOD_SOL_QWEN_SLOT_KV=1' @src -o $exe;RequireExit
& $exe none;RequireExit
& $exe disabled;RequireExit
Copy-Item -LiteralPath $exe -Destination $fault.FullName
Copy-Item -LiteralPath $exe -Destination $missing.FullName
& $Compiler @base -shared "$PSScriptRoot/sol_slot_kv_fault_shim.cpp" -o (Join-Path $fault.FullName blood_m193.dll);RequireExit
try{
 foreach($mode in 'rc','native','code','action','value','marker','trap','thread'){
  $env:SOL_SLOT_KV_FAULT=$mode; & (Join-Path $fault.FullName slot_kv.exe) $mode;RequireExit
 }
}finally{Remove-Item Env:SOL_SLOT_KV_FAULT -ErrorAction SilentlyContinue}
& (Join-Path $missing.FullName slot_kv.exe) missing;RequireExit
foreach($mode in 'off','zero','on'){
 $flags=@();if($mode -eq 'on'){$flags=@('-DBLOOD_SOL_QWEN_SLOT_KV=1')}elseif($mode -eq 'zero'){$flags=@('-DBLOOD_SOL_QWEN_SLOT_KV=0')}
 if($mode -ne 'on'){
  $dark=Join-Path $fault.FullName "slot_kv_$mode.exe"
  & $Compiler @base @flags @src -o $dark;RequireExit
  & $dark compile-disabled;RequireExit
 }
 if($CudaInclude){
  foreach($tu in 'src/models/qwen4exp/serve/slots.cpp','src/core/sol_slot_kv.cpp'){
   & $Compiler @base @flags -DBASALT_CUDA_CC=120 -DBLOOD_M248_KV_ADMISSION=1 "-I$CudaInclude" "-I$CudaInclude/cccl" -fsyntax-only "$root/$tu";RequireExit
   "PASS $mode $tu"
  }
 }
}
