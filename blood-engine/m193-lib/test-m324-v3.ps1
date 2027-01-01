param([Parameter(Mandatory=$true)][string]$FrozenDll,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='clang++',
 [string]$Vocab='', [string]$Merges='', [string]$Types='')
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$env:CUDA_VISIBLE_DEVICES='-1'
New-Item -ItemType Directory -Force $Output|Out-Null
$Output=(Resolve-Path $Output).Path
foreach($mode in @('real','fake','missing')){New-Item -ItemType Directory -Force "$Output/$mode"|Out-Null}
Copy-Item $FrozenDll "$Output/real/blood_m193.dll" -Force
$files=@('src/program/tokenizer/bpe.cpp','src/program/tokenizer/bpe_merge.cpp','src/program/tokenizer/pretok_qwen35.cpp','src/program/tokenizer/pretok_cased.cpp','src/program/tokenizer/unicode_flags.cpp','src/program/json_scan.cpp','src/core/m316_blood_merge_table.cpp','src/core/m317_blood_vocab_unspell.cpp','src/core/m324_blood_merges_parse.cpp')|ForEach-Object{"$root/$_"}
$flags=@('-std=c++20','-O2','-D_CRT_SECURE_NO_WARNINGS','-DBLOOD_M316_MERGE_TABLE=1','-DBLOOD_M317_VOCAB_UNSPELL=1','-DBLOOD_M324_MERGES_PARSE=1',"-I$root/include","-I$root/src","-I$root/src/program/tokenizer")
& $Clang @flags @files "$PSScriptRoot/m324_v3_consumer.cpp" -o "$Output/real/test.exe"
if($LASTEXITCODE){throw 'consumer compile failed'}
& $Clang -std=c++20 -shared -D_CRT_SECURE_NO_WARNINGS "$PSScriptRoot/m324_v3_fault_shim.cpp" -o "$Output/fake/blood_m193.dll"
if($LASTEXITCODE){throw 'shim compile failed'}
foreach($m in @('fake','missing')){Copy-Item "$Output/real/test.exe" "$Output/$m/test.exe" -Force}
& "$Output/real/test.exe" real
if($LASTEXITCODE){throw 'real consumer failed'}
foreach($m in @('version','short','id','concat','wrong_pair','marker','badrank')){
  $env:M324_FAKE_MODE=$m; Write-Output "M324 fake=$m"
  & "$Output/fake/test.exe" fake
  if($LASTEXITCODE){throw "fake $m failed"}
}
& "$Output/missing/test.exe" fake
if($LASTEXITCODE){throw 'missing consumer failed'}
& python "$PSScriptRoot/test-m324-v3-raw.py" $FrozenDll
if($LASTEXITCODE){throw 'ABI raw failed'}
if($Vocab -and $Merges -and $Types){
  & "$Output/real/test.exe" $Vocab $Merges $Types
  if($LASTEXITCODE){throw 'actual tokenizer fixture failed'}
}
