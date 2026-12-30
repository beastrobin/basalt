# Native-only Blood frontend. CPU build/check; does not launch inference.
param(
    [Parameter(Mandatory=$true)][string]$BasaltRoot,
    [Parameter(Mandatory=$true)][string]$BloodExe,
    [Parameter(Mandatory=$true)][string]$BloodStdStore,
    [Parameter(Mandatory=$true)][string]$LLVMRoot,
    [string]$VsRoot, [string]$MsvcRoot, [string]$KitsRoot,
    [string]$SdkVersion='10.0.26100.0', [string]$CudaRoot,
    [string]$CMakeExe, [string]$NinjaExe, [string]$GitExe, [string]$PythonExe,
    [int]$Jobs=6, [switch]$FrontendOnly, [string]$MusePack, [string]$Gemma31Pack, [string]$Gemma26Pack
)
$ErrorActionPreference='Stop'
$repo=$PSScriptRoot
$pin='09a63c28966a905ba28752d74fd99a7ce970c961'
$base=if($VsRoot){$VsRoot}else{Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/2022/BuildTools'}
$vc=if($MsvcRoot){$MsvcRoot}else{Join-Path $base 'VC/Tools/MSVC/14.44.35207'}
$kit=if($KitsRoot){$KitsRoot}else{Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10'}
$cuda=if($CudaRoot){$CudaRoot}elseif($env:CUDA_PATH){$env:CUDA_PATH}else{Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit/CUDA/v13.3'}
$git=if($GitExe){$GitExe}else{(Get-Command git -ErrorAction Stop).Source}
$hostbin=Join-Path $vc 'bin/Hostx64/x64'
function Invoke-Checked($exe,[string[]]$arguments){ & $exe @arguments; if($LASTEXITCODE -ne 0){throw "$exe failed: $LASTEXITCODE"} }
$version=& $BloodExe --version
if($LASTEXITCODE -ne 0 -or $version -notmatch '^blood 0\.0\.21 \('){throw 'Expected Blood 0.0.21'}
if(!(Test-Path -LiteralPath $BloodStdStore -PathType Container)){throw 'Blood std store missing'}
if(!$FrontendOnly){
    & (Join-Path $repo 'm86/build-v012.ps1') -BasaltRoot $BasaltRoot -Jobs $Jobs -StageRuntime -VsRoot $VsRoot -MsvcRoot $MsvcRoot -KitsRoot $KitsRoot -SdkVersion $SdkVersion -CudaRoot $CudaRoot -CMakeExe $CMakeExe -NinjaExe $NinjaExe -GitExe $GitExe -PythonExe $PythonExe -MusePack $MusePack -Gemma31Pack $Gemma31Pack -Gemma26Pack $Gemma26Pack
}
$env:Path=@("$env:SystemRoot/System32",$env:SystemRoot,$hostbin,"$kit/bin/$SdkVersion/x64","$cuda/bin","$cuda/bin/x64",$LLVMRoot) -join ';'
$env:INCLUDE=@("$vc/include","$kit/Include/$SdkVersion/ucrt","$kit/Include/$SdkVersion/um","$kit/Include/$SdkVersion/shared") -join ';'
$env:LIB=@("$vc/lib/x64","$kit/Lib/$SdkVersion/ucrt/x64","$kit/Lib/$SdkVersion/um/x64","$cuda/lib/x64") -join ';'
$env:BLOOD_CC=Join-Path $LLVMRoot 'clang.exe'
$env:BLOOD_STD_STORE=$BloodStdStore
foreach($name in 'LIBPATH','CL','_CL_','LINK','_LINK_','BLOOD_DB','BLOOD_BB88_REAL_AUTH','BLOOD_BB88_STOCK_AUTH','BLOOD_GPU_UUID','BLOOD_GPU_PCI','BLOOD_GPU_INDEX') {[Environment]::SetEnvironmentVariable($name,$null,'Process')}
$env:CUDA_VISIBLE_DEVICES='-1'
$stage=Join-Path $repo ('build/app-'+[guid]::NewGuid().ToString('N'))
$native=Join-Path $stage 'native'
$src=Join-Path $stage 'src'
$tokenizerSource=Join-Path $stage 'upstream-tokenizer'
foreach($dir in $stage,$native,$src,$tokenizerSource){New-Item -ItemType Directory -Force -Path $dir|Out-Null}
Copy-Item -LiteralPath (Join-Path $repo 'app/package.blood') -Destination $stage
Copy-Item -Path (Join-Path $repo 'app/src/*') -Destination $src
$archive=Join-Path $stage 'tokenizer.tar'
Invoke-Checked $git @('-c','core.autocrlf=false','-c','core.eol=lf','-C',$BasaltRoot,'archive','--format=tar','-o',$archive,$pin,'include/basalt','src/program/tokenizer','src/program/json_scan.cpp')
Invoke-Checked "$env:SystemRoot/System32/tar.exe" @('-xf',$archive,'-C',$tokenizerSource)
$tokenizer=Join-Path $tokenizerSource 'src/program/tokenizer'
Invoke-Checked (Join-Path $hostbin 'cl.exe') @('/nologo','/c','/std:c++20','/EHsc','/MD','/O2','/utf-8',"/I$tokenizerSource/include","/I$tokenizer","/Fo$native/","$tokenizer/bpe.cpp","$tokenizer/bpe_merge.cpp","$tokenizer/pretok_qwen35.cpp","$tokenizer/pretok_cased.cpp","$tokenizer/unicode_flags.cpp","$tokenizerSource/src/program/json_scan.cpp",(Join-Path $src 'tokenizer_adapter.cpp'))
Invoke-Checked (Join-Path $hostbin 'lib.exe') @('/nologo',"/OUT:$native/bb_qwen_tokenizer.lib","$native/bpe.obj","$native/bpe_merge.obj","$native/pretok_qwen35.obj","$native/pretok_cased.obj","$native/unicode_flags.obj","$native/json_scan.obj","$native/tokenizer_adapter.obj")
Push-Location $stage
try {
    Invoke-Checked $BloodExe @('--db',"$stage/blood-store",'check')
    Invoke-Checked $BloodExe @('--db',"$stage/blood-store",'build','bbm5a.main','--release','--opt','1','-o',"$stage/blood-basalt.exe")
} finally { Pop-Location }
if(!$FrontendOnly){
    Copy-Item -LiteralPath (Join-Path $repo 'm89/native/bb88_bridge.dll') -Destination $stage
}
Write-Output "Built frontend: $stage/blood-basalt.exe"
