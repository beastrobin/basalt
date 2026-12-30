param(
    [string]$BloodExe=(Join-Path $env:LOCALAPPDATA 'Programs/Blood/bin/blood.exe'),
    [string]$BloodStdStore=(Join-Path $env:LOCALAPPDATA 'Programs/Blood/share/blood/std-store-0.0.21-14a9f40f751a'),
    [string]$LLVMRoot=(Join-Path $env:ProgramFiles 'LLVM/bin'),
    [string]$MsvcRoot=(Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207'),
    [string]$KitsRoot=(Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10'),
    [string]$SdkVersion='10.0.26100.0',
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$hostbin=Join-Path $MsvcRoot 'bin/Hostx64/x64'
$py=(Get-Command python -ErrorAction Stop).Source
$env:PATH=@("$env:SystemRoot/System32",$env:SystemRoot,$hostbin,"$KitsRoot/bin/$SdkVersion/x64",$LLVMRoot,(Split-Path $BloodExe),(Split-Path $py)) -join ';'
$env:INCLUDE=@("$MsvcRoot/include","$KitsRoot/Include/$SdkVersion/ucrt","$KitsRoot/Include/$SdkVersion/um","$KitsRoot/Include/$SdkVersion/shared") -join ';'
$env:LIB=@("$MsvcRoot/lib/x64","$KitsRoot/Lib/$SdkVersion/ucrt/x64","$KitsRoot/Lib/$SdkVersion/um/x64") -join ';'
$env:BLOOD_CC=Join-Path $LLVMRoot 'clang.exe'
$env:BLOOD_STD_STORE=$BloodStdStore
$env:CUDA_VISIBLE_DEVICES='-1'
foreach($name in 'LIBPATH','CL','_CL_','LINK','_LINK_','BLOOD_DB'){[Environment]::SetEnvironmentVariable($name,$null,'Process')}
$version=& $BloodExe --version
if($LASTEXITCODE -ne 0 -or $version -notmatch '^blood 0\.0\.21 \('){throw 'Blood 0.0.21 required'}
# Embed the one HTML resource in the native PE at build time.
& $py -c "from pathlib import Path; b=Path('assets/index.html').read_bytes(); Path('src/ui_asset.h').write_text('static const unsigned char desktop_ui[]={'+','.join(map(str,b))+'};\n', encoding='ascii')"
if($LASTEXITCODE -ne 0){throw 'Asset embedding failed'}
& $BloodExe check
if($LASTEXITCODE -ne 0){throw 'Blood check failed'}
if(!$CheckOnly){
    New-Item -ItemType Directory -Force build|Out-Null
    & $BloodExe build desktop.main --release --opt 1 -o build/BloodBasaltDesktop.exe
    if($LASTEXITCODE -ne 0){throw 'Blood build failed'}
}
