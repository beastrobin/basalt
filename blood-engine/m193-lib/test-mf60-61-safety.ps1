param([Parameter(Mandatory=$true)][string]$FrozenDll,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='clang++',[Parameter(Mandatory=$true)][string]$CudaInclude,[string]$Python='python')
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$env:CUDA_VISIBLE_DEVICES='-1'
if(Test-Path -LiteralPath $Output){throw 'Output must be a new directory'}
New-Item -ItemType Directory -Path $Output|Out-Null
$Output=(Resolve-Path $Output).Path
& $Python "$PSScriptRoot/extract-mf60-61-consumers.py" $root $Output
if($LASTEXITCODE){throw 'exact consumer extraction failed'}
$flags=@('-std=c++20','-O1','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN','-D_CRT_SECURE_NO_WARNINGS',"-I$root/include","-I$root/src","-I$Output","-I$CudaInclude","-I$CudaInclude/cccl",'-DBASALT_CUDA_CC=120')
$files=@("$PSScriptRoot/mf60_61_safety_cpu.cpp","$root/src/core/mf60_ernie55_session_host.cpp","$root/src/core/mf61_ernie55_dspark_host.cpp")
$macros=@('BLOOD_MF60_ERNIE55_SESSION_HOST','BLOOD_MF61_ERNIE55_DSPARK_HOST')
foreach($mode in 'real','fake','missing','noversion','wrongversion','off','zero'){New-Item -ItemType Directory "$Output/$mode"|Out-Null}
Copy-Item -LiteralPath $FrozenDll -Destination "$Output/real/blood_m193.dll"
foreach($mode in 'real','off','zero'){
 $defs=@(if($mode -eq 'real'){$macros|ForEach-Object{"-D$_=1"}}elseif($mode -eq 'zero'){$macros|ForEach-Object{"-D$_=0"}})
 & $Clang @flags @defs @files '-o' "$Output/$mode/consumer.exe"
 if($LASTEXITCODE){throw "compile failed $mode"}
 if($mode -ne 'real'){Copy-Item -LiteralPath $FrozenDll -Destination "$Output/$mode/blood_m193.dll"}
 Push-Location "$Output/$mode";try{& "$Output/$mode/consumer.exe" $mode;if($LASTEXITCODE){throw "actual consumer failed $mode"}}finally{Pop-Location}
 foreach($f in 'dspark.cpp','session.cpp','pack.cpp','model.cpp','memory_plan.cpp'){
  & $Clang @flags @defs '-fsyntax-only' "$root/src/models/ernie55/$f"
  if($LASTEXITCODE){throw "syntax failed $mode $f"};"ACTUAL_SYNTAX_OK $mode $f"
 }
}
foreach($mode in 'fake','missing','noversion','wrongversion'){
 Copy-Item -LiteralPath "$Output/real/consumer.exe" -Destination "$Output/$mode/consumer.exe"
 if($mode -ne 'missing'){
  $defs=@(if($mode -eq 'wrongversion'){'-DOLD_VERSION'}elseif($mode -eq 'noversion'){'-DNO_VERSION'})
  & $Clang @flags @defs '-shared' "$PSScriptRoot/mf60_61_safety_fake.cpp" '-o' "$Output/$mode/blood_m193.dll"
  if($LASTEXITCODE){throw "fake compile failed $mode"}
 }
 Push-Location "$Output/$mode";try{& "$Output/$mode/consumer.exe" $mode;if($LASTEXITCODE){throw "fallback consumer failed $mode"}}finally{Pop-Location}
}
& $Python "$PSScriptRoot/test-mf60-61-raw.py" "$Output/real/blood_m193.dll"
if($LASTEXITCODE){throw 'raw DLL tests failed'}
