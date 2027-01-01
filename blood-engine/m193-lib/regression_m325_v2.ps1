param(
 [Parameter(Mandatory=$true)][string]$FrozenDll,
 [Parameter(Mandatory=$true)][string]$Output,
 [Parameter(Mandatory=$true)][string]$Clang,
 [Parameter(Mandatory=$true)][string]$Python
)
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Output){throw 'new output directory required'}
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
New-Item -ItemType Directory -Path $Output|Out-Null
$out=(Resolve-Path -LiteralPath $Output).Path
$dll=(Resolve-Path -LiteralPath $FrozenDll).Path
$env:CUDA_VISIBLE_DEVICES='-1'
Copy-Item -LiteralPath $dll -Destination "$out/blood_m193.dll"
$base=@('-std=c++20','-O1','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN','-D_CRT_SECURE_NO_WARNINGS',"-I$root/include","-I$root/src","-I$root/src/platform",'-DBLOOD_M318_DIRECT_READ=1','-DBLOOD_M322_FILEREADS_CONSUMER=1')
function RequireExit {if($LASTEXITCODE -ne 0){throw "command failed: $LASTEXITCODE"}}
& $Python -B "$PSScriptRoot/extract_m325_test_direct.py" "$root/src/platform/direct_file.cpp" "$out/direct_file_test.cpp";RequireExit
$src=@("$PSScriptRoot/m325_v2_actual_file_reads.cpp","$root/src/core/file_reads.cpp","$root/src/core/m325_blood_staged_batch.cpp","$root/src/core/m318_blood_direct_read.cpp","$root/src/core/m322_blood_filedreads_consumer.cpp","$out/direct_file_test.cpp","$root/src/platform/file.cpp","$root/src/platform/memory_advise.cpp","$root/src/platform/log.cpp")
& $Clang @base '-DBLOOD_M325_STAGED_BATCH=1' @src -o "$out/actual.exe";RequireExit
& $Python -B "$PSScriptRoot/test_m325_v2_raw.py" $dll;RequireExit
Push-Location $out
try {
 foreach($mode in 'normal','partial','waitfail','badblob'){foreach($gate in 'off','on'){& ./actual.exe $mode $gate;RequireExit}}
}finally{Pop-Location}
$f=New-Item -ItemType Directory -Path "$out/fault"
Copy-Item -LiteralPath "$out/actual.exe" -Destination "$f/actual.exe"
& $Clang @base -shared "$PSScriptRoot/m325_v2_fault_shim.cpp" -o "$f/blood_m193.dll";RequireExit
Push-Location $f
try {
 foreach($fault in 'abi','rc','count','index','short','range','counter','marker','trap'){
  $env:SOL_M325_FAULT=$fault
  foreach($mode in 'normal','partial','waitfail'){Write-Output "$fault $mode";& ./actual.exe $mode on;RequireExit}
 }
}finally{Remove-Item Env:SOL_M325_FAULT -ErrorAction SilentlyContinue;Pop-Location}
foreach($mode in 'off','zero','on'){
 $defs=@();if($mode -eq 'on'){$defs=@('-DBLOOD_M325_STAGED_BATCH=1')}elseif($mode -eq 'zero'){$defs=@('-DBLOOD_M325_STAGED_BATCH=0')}
 foreach($tu in 'src/core/file_reads.cpp','src/core/m325_blood_staged_batch.cpp'){
   & $Clang @base @defs -fsyntax-only "$root/$tu";RequireExit
   "PASS $mode $tu"
 }
}
Get-FileHash -LiteralPath "$out/actual.exe","$out/blood_m193.dll","$f/blood_m193.dll"
