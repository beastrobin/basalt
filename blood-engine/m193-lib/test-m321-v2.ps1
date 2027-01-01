param([Parameter(Mandatory=$true)][string]$FrozenDll,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='clang++')
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$env:CUDA_VISIBLE_DEVICES='-1'
New-Item -ItemType Directory -Force $Output|Out-Null
$Output=(Resolve-Path $Output).Path
& python "$PSScriptRoot/extract-m321-v2-consumer.py" $root $Output
if($LASTEXITCODE){throw 'extract failed'}
foreach($m in @('real','missing','wrong','fake','off','zero')){
  New-Item -ItemType Directory -Force "$Output/$m"|Out-Null
}
Copy-Item $FrozenDll "$Output/real/blood_m193.dll" -Force
$flags=@('-std=c++20','-O1','-D_CRT_SECURE_NO_WARNINGS',"-I$root/include")
$files=@("$Output/candidate.cpp","$root/src/core/m321_blood_loader_staging.cpp")
foreach($m in @('real','off','zero')){
  $argsList=@($flags)
  if($m -eq 'real'){$argsList+='-DBLOOD_M321_LOADER_STAGING=1'}
  if($m -eq 'zero'){$argsList+='-DBLOOD_M321_LOADER_STAGING=0'}
  & $Clang @argsList @files -o "$Output/$m/test.exe"
  if($LASTEXITCODE){throw "compile $m failed"}
}
foreach($m in @('missing','wrong','fake')){Copy-Item "$Output/real/test.exe" "$Output/$m/test.exe" -Force}
foreach($m in @('wrong','fake')){
  $version=if($m -eq 'wrong'){1}else{2}
  & $Clang -std=c++20 -shared "-DVERSION=$version" "$PSScriptRoot/m321_v2_fault_shim.cpp" -o "$Output/$m/blood_m193.dll"
  if($LASTEXITCODE){throw "shim $m failed"}
}
$env:BLOOD_M321_LOADER_STAGING='0'; & "$Output/real/test.exe" 0
if($LASTEXITCODE){throw 'runtime off failed'}
$env:BLOOD_M321_LOADER_STAGING='1';foreach($m in @('real','missing','wrong','fake','off','zero')){
  $expected=if($m -eq 'real'){11}else{0}
  Write-Output "M321 mode=$m"
  & "$Output/$m/test.exe" $expected
  if($LASTEXITCODE){throw "consumer $m failed"}
}
& python "$PSScriptRoot/test-m321-v2-raw.py" $FrozenDll
if($LASTEXITCODE){throw 'raw ABI failed'}
