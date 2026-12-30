# CPU-only fresh Basalt v0.12 native bridge build. No real inference or GPU access.
param([Parameter(Mandatory=$true)][string]$BasaltRoot, [int]$Jobs=8, [switch]$ConfigureOnly, [switch]$StockOnly, [switch]$StageRuntime, [string]$VsRoot, [string]$MsvcRoot, [string]$KitsRoot, [string]$SdkVersion='10.0.26100.0', [string]$CudaRoot, [string]$CMakeExe, [string]$NinjaExe, [string]$GitExe, [string]$PythonExe)
$ErrorActionPreference='Stop'
if($StockOnly -and $StageRuntime){throw 'StockOnly cannot stage the Blood runtime'}
$repo=(Split-Path $PSScriptRoot -Parent).Replace("\","/")
$pin='09a63c28966a905ba28752d74fd99a7ce970c961'
$work=if($StockOnly){Join-Path $repo 'build/v012-stock'}else{Join-Path $repo 'build/v012'}
$stage=Join-Path $work 'upstream'
$build=Join-Path $work 'cmake'
$base=if($VsRoot){$VsRoot}else{Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/2022/BuildTools'}
$vc=if($MsvcRoot){$MsvcRoot}else{Join-Path $base 'VC/Tools/MSVC/14.44.35207'}
$kit=if($KitsRoot){$KitsRoot}else{Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10'}
$sdk=$SdkVersion
$cuda=if($CudaRoot){$CudaRoot}elseif($env:CUDA_PATH){$env:CUDA_PATH}else{Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit/CUDA/v13.3'}
$cmake=if($CMakeExe){$CMakeExe}else{Join-Path $base 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'}
$ninja=if($NinjaExe){$NinjaExe}else{Join-Path $base 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'}
$git=if($GitExe){$GitExe}else{(Get-Command git -ErrorAction Stop).Source}
$py=if($PythonExe){$PythonExe}else{(Get-Command python -ErrorAction Stop).Source}
$base=$base.Replace("\","/"); $vc=$vc.Replace("\","/"); $kit=$kit.Replace("\","/"); $cuda=$cuda.Replace("\","/"); $cmake=$cmake.Replace("\","/"); $ninja=$ninja.Replace("\","/"); $git=$git.Replace("\","/"); $py=$py.Replace("\","/")
$hostbin="$vc/bin/Hostx64/x64"
$env:Path=@("$env:SystemRoot/System32",$env:SystemRoot,$hostbin,"$kit/bin/$sdk/x64","$cuda/bin","$cuda/bin/x64",(Split-Path $git),(Split-Path $ninja), (Split-Path $py)) -join ';'
$env:CUDA_PATH=$cuda
$env:VCINSTALLDIR="$base/VC/"
$env:VCToolsInstallDir="$vc/"
$env:WindowsSdkDir="$kit/"
$env:WindowsSDKVersion="$sdk/"
$env:INCLUDE=@("$vc/include","$kit/Include/$sdk/ucrt","$kit/Include/$sdk/um","$kit/Include/$sdk/shared") -join ';'
$env:LIB=@("$vc/lib/x64","$kit/Lib/$sdk/ucrt/x64","$kit/Lib/$sdk/um/x64","$cuda/lib/x64") -join ';'
foreach($name in 'LIBPATH','CL','_CL_','LINK','_LINK_','NVCC_PREPEND_FLAGS','NVCC_APPEND_FLAGS','NVCC_CCBIN','BLOOD_BB88_REAL_AUTH','BLOOD_BB88_STOCK_AUTH','BLOOD_BB88_SPEC_MODE','BLOOD_BB88_SPEC_WIDTH','BLOOD_BB88_ADAPTIVE','BLOOD_BB88_PREFILL_MODE') {[Environment]::SetEnvironmentVariable($name,$null,'Process')}
$env:CUDA_VISIBLE_DEVICES='-1'
function Invoke-Checked($exe,[string[]]$arguments){ & $exe @arguments; if($LASTEXITCODE -ne 0){throw "$exe failed: $LASTEXITCODE"} }
if($StockOnly){
    if(!(Test-Path "$stage/.git")){
        if(Test-Path $stage){throw "Incomplete stock stage: $stage"}
        New-Item -ItemType Directory -Force -Path $work | Out-Null
        Invoke-Checked $git @('clone','--shared','--no-checkout',$BasaltRoot,$stage)
        Invoke-Checked $git @('-C',$stage,'checkout','--detach',$pin)
    }
    if((& $git -C $stage rev-parse HEAD).Trim() -ne $pin){throw 'Stock source pin mismatch'}
    if(& $git -C $stage status --porcelain --untracked-files=no){throw 'Stock source has tracked modifications'}
}else{
if(!(Test-Path "$stage/.bb_pin")){
    if(Test-Path $stage){throw "Incomplete existing stage: $stage. Use another clean build directory."}
    New-Item -ItemType Directory -Path $stage -Force | Out-Null
    $archive=Join-Path $repo 'build/v012/upstream.tar'
    Invoke-Checked $git @('-C',$BasaltRoot,'archive','--format=tar','-o',$archive,$pin)
    Invoke-Checked "$env:SystemRoot/System32/tar.exe" @('-xf',$archive,'-C',$stage)
    Set-Content -LiteralPath "$stage/.bb_pin" -Value $pin
}
if((Get-Content "$stage/.bb_pin" -Raw).Trim() -ne $pin){throw 'Source stage pin mismatch'}
Invoke-Checked $py @((Join-Path $PSScriptRoot 'patch_v012.py'),$stage)
}
Invoke-Checked $cmake @('-S',$stage,'-B',$build,'-G','Ninja',"-DCMAKE_MAKE_PROGRAM=$ninja","-DCMAKE_C_COMPILER=$hostbin/cl.exe","-DCMAKE_CXX_COMPILER=$hostbin/cl.exe","-DCMAKE_CUDA_COMPILER=$cuda/bin/nvcc.exe","-DCMAKE_CUDA_HOST_COMPILER=$hostbin/cl.exe",'-DCMAKE_CUDA_ARCHITECTURES=120','-DBASALT_MODELS=qwen4exp;museglimmer;gemma4;qwen35;mistral5','-DBUILD_TESTING=OFF','-DBASALT_PYTHON_ENV=OFF','-DCMAKE_BUILD_TYPE=Release',"-DBB_REPO=$repo")
if(!$ConfigureOnly){
    if($StockOnly){Invoke-Checked $cmake @('--build',$build,'--target','basalt','basalt-bench','--parallel',"$Jobs")}
    else{Invoke-Checked $cmake @('--build',$build,'--target','bb88_bridge','bb88_contract','--parallel',"$Jobs")}
}




if($StageRuntime -and !$ConfigureOnly){
    $report=Join-Path $work 'mock-stage.json'
    # M104: the generic-architecture metadata check probes the installed Muse pack when it is present;
    # otherwise the contract's deferred branch (the probe's error path) is what the CPU-only pass proves.
    $musepack=$env:BLOOD_M104_MUSE_PACK
    if($musepack -and (Test-Path -LiteralPath $musepack)){$env:BLOOD_M104_MUSE_PACK=$musepack}else{Remove-Item Env:BLOOD_M104_MUSE_PACK -ErrorAction SilentlyContinue}
    # M106: the Gemma4 metadata checks probe the installed packs when present (dense 31B + MoE 26B-A4B);
    # otherwise the contract's deferred branch (the probe's error path) is what the CPU-only pass proves.
    $g31pack=$env:BLOOD_M106_GEMMA_PACK_31B
    if($g31pack -and (Test-Path -LiteralPath $g31pack)){$env:BLOOD_M106_GEMMA_PACK_31B=$g31pack}else{Remove-Item Env:BLOOD_M106_GEMMA_PACK_31B -ErrorAction SilentlyContinue}
    $g26pack=$env:BLOOD_M106_GEMMA_PACK_26B
    if($g26pack -and (Test-Path -LiteralPath $g26pack)){$env:BLOOD_M106_GEMMA_PACK_26B=$g26pack}else{Remove-Item Env:BLOOD_M106_GEMMA_PACK_26B -ErrorAction SilentlyContinue}
    $q35pack=$env:BLOOD_M109_Q35_PACK
    if($q35pack -and (Test-Path -LiteralPath $q35pack)){$env:BLOOD_M109_Q35_PACK=$q35pack}else{Remove-Item Env:BLOOD_M109_Q35_PACK -ErrorAction SilentlyContinue}
    $m5pack=$env:BLOOD_M109_M5_PACK
    if($m5pack -and (Test-Path -LiteralPath $m5pack)){$env:BLOOD_M109_M5_PACK=$m5pack}else{Remove-Item Env:BLOOD_M109_M5_PACK -ErrorAction SilentlyContinue}
    Invoke-Checked (Join-Path $build 'bb88_contract.exe') @('--report',$report)
    $mock=Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
    if($mock.fail -ne 0 -or $mock.pass -ne 64){throw 'CPU mock contract failed; refusing runtime stage'}
    $dll=Join-Path $build 'bb88_bridge.dll'
    $destination=Join-Path $repo 'm89/native'
    New-Item -ItemType Directory -Force -Path $destination | Out-Null
    $staged=Join-Path $destination 'bb88_bridge.dll'
    Copy-Item -LiteralPath $dll -Destination $staged
    if((Get-FileHash $dll).Hash -ne (Get-FileHash $staged).Hash){throw 'Staged bridge SHA256 mismatch'}
}
