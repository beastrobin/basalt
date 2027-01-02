# Build from an x64 Visual Studio developer shell. Source/CPU steps only by
# default; no model is downloaded or opened, and CUDA devices stay hidden.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$BuildRoot,
    [string]$ExternalBuildParent,
    [string]$CMakeExe='cmake', [string]$NinjaExe='ninja', [string]$PythonExe='python',
    [string]$BloodExe, [string]$BloodStdStore, [string]$LLVMRoot,
    [ValidateRange(1,32)][int]$Jobs=4,
    [ValidateRange(0,10000)][int]$ExpectedCompileCommands=0,
    [switch]$RequireAvxNeConvert,
    [switch]$BuildCpuArtifacts,
    [switch]$BuildBridge
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
# Source-local builds retain the original default. External builds require a
# caller-selected existing ordinary local parent and a new direct child.
function Resolve-BloodBuildRoot([string]$Requested,[string]$Source,[string]$DefaultParent,[string]$ExternalParent){
    $prefix=[IO.Path]::GetFullPath($DefaultParent)+[IO.Path]::DirectorySeparatorChar
    if(!$ExternalParent){
        $root=[IO.Path]::GetFullPath($Requested)
        if(!$root.StartsWith($prefix,[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $root)){
            throw 'BuildRoot must be a nonexistent directory below blood-engine/build.'
        }
        return $root
    }
    # Disallow relative, drive-relative, device and UNC forms before
    # normalization. Only a fixed local Windows drive is supported.
    if($Requested -notmatch '^[A-Za-z]:[\\/]' -or $ExternalParent -notmatch '^[A-Za-z]:[\\/]'){
        throw 'External build paths must be absolute local drive paths.'
    }
    $leaf=[IO.Path]::GetFileName($Requested)
    if(!$leaf -or $leaf.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0 -or
        $leaf.EndsWith('.') -or $leaf.EndsWith(' ') -or
        $leaf -match '^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)'){
        throw 'External build directory name is not an ordinary file name.'
    }
    $root=[IO.Path]::GetFullPath($Requested)
    $parent=[IO.Path]::GetFullPath($ExternalParent)
    $drive=[IO.DriveInfo]::new([IO.Path]::GetPathRoot($parent))
    if($drive.DriveType -ne [IO.DriveType]::Fixed){throw 'External build parent must be on a fixed local drive.'}
    $dir=Get-Item -LiteralPath $parent -Force -ErrorAction Stop
    if(!$dir.PSIsContainer){throw 'External build parent must be an existing directory.'}
    # Every ancestor must be ordinary, so a junction/symlink cannot silently
    # redirect source manifests or bulk output to another volume.
    for($d=$dir;$null -ne $d;$d=$d.Parent){
        if(($d.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){
            throw 'External build parent or ancestor is a reparse point.'
        }
    }
    $parent=$dir.FullName.TrimEnd([char[]]'\/')
    $sourceFull=[IO.Path]::GetFullPath($Source).TrimEnd([char[]]'\/')
    $rootParentRaw=[IO.Path]::GetDirectoryName($root)
    if(!$rootParentRaw){throw 'External BuildRoot must be a direct child of ExternalBuildParent.'}
    $rootParent=$rootParentRaw.TrimEnd([char[]]'\/')
    if(![string]::Equals($rootParent,$parent,[StringComparison]::OrdinalIgnoreCase)){
        throw 'External BuildRoot must be a direct child of ExternalBuildParent.'
    }
    $sep=[IO.Path]::DirectorySeparatorChar
    if([string]::Equals($parent,$sourceFull,[StringComparison]::OrdinalIgnoreCase) -or
        $parent.StartsWith($sourceFull+$sep,[StringComparison]::OrdinalIgnoreCase) -or
        $sourceFull.StartsWith($parent+$sep,[StringComparison]::OrdinalIgnoreCase)){
        throw 'External build parent must not overlap the source checkout.'
    }
    # Enumerate the immediate parent to recognize even a dangling reparse
    # point at the requested output name; never reuse any existing entry.
    if(@(Get-ChildItem -LiteralPath $dir.FullName -Force -ErrorAction Stop |
        Where-Object {[string]::Equals($_.Name,$leaf,[StringComparison]::OrdinalIgnoreCase)}).Count -ne 0){
        throw 'External BuildRoot must not already exist.'
    }
    return $root
}
$root=Resolve-BloodBuildRoot $BuildRoot $repo (Join-Path $PSScriptRoot 'build') $ExternalBuildParent
if($BuildBridge -and !$BuildCpuArtifacts){throw 'BuildBridge requires fresh BuildCpuArtifacts.'}
Get-ChildItem Env: | Where-Object Name -like 'BLOOD_*' | ForEach-Object {
    [Environment]::SetEnvironmentVariable($_.Name,$null,'Process')
}
$env:CUDA_VISIBLE_DEVICES='-1'
$env:BLOOD_TOOLCHAIN='local';$env:BLOOD_TOOLCHAIN_AUTO='0';$env:BLOOD_OFFLINE='1'
function Checked([string]$exe,[string[]]$argv){
    & $exe @argv
    if($LASTEXITCODE -ne 0){throw "Build command failed ($LASTEXITCODE): $exe"}
}
function NewBuildDirectory([string]$p){New-Item -ItemType Directory -Path $p -Force | Out-Null}
function CopyBuildFile([string]$src,[string]$dst){
    if(!(Test-Path -LiteralPath $src -PathType Leaf)){throw "Missing build input/artifact: $src"}
    Copy-Item -LiteralPath $src -Destination $dst
}
$cmake=(Get-Command $CMakeExe -ErrorAction Stop).Source
$ninja=(Get-Command $NinjaExe -ErrorAction Stop).Source
$py=(Get-Command $PythonExe -ErrorAction Stop).Source
$git=(Get-Command git -ErrorAction Stop).Source
$cl=(Get-Command cl.exe -ErrorAction Stop).Source
$lib=(Get-Command lib.exe -ErrorAction Stop).Source
$nvcc=(Get-Command nvcc.exe -ErrorAction Stop).Source
$cudaVersion=(& $nvcc --version)
if($LASTEXITCODE -ne 0 -or (($cudaVersion -join " ") -notmatch 'release 13\.3(?:,|\s|$)')){throw 'Expected CUDA Toolkit 13.3.'}
$developerPath=$env:Path
$clCmake=$cl.Replace('\','/')
$nvccCmake=$nvcc.Replace('\','/')
$head=(& $git -C $repo rev-parse HEAD).Trim()
if($LASTEXITCODE -ne 0 -or !$head -or (& $git -C $repo status --porcelain --untracked-files=no)){
    throw 'Build requires a clean committed source checkout.'
}
# Resolve and validate CPU toolchain paths before creating any output tree. An
# LLVM installation root or its bin directory is accepted, never guessed.
if($BuildCpuArtifacts){
    if(!$BloodExe -or !$BloodStdStore -or !$LLVMRoot){throw 'Specify BloodExe, BloodStdStore and LLVMRoot.'}
    if(!(Test-Path -LiteralPath $BloodExe -PathType Leaf)){throw 'BloodExe must be the installed blood.exe file.'}
    if(!(Test-Path -LiteralPath $BloodStdStore -PathType Container)){throw 'BloodStdStore must be the matching standard store directory.'}
    if(!(Test-Path -LiteralPath $LLVMRoot -PathType Container)){throw 'LLVMRoot must be an LLVM installation directory or its bin directory.'}
    $blood=(Resolve-Path -LiteralPath $BloodExe).Path
    $env:BLOOD_STD_STORE=(Resolve-Path -LiteralPath $BloodStdStore).Path
    $llvmRootResolved=(Resolve-Path -LiteralPath $LLVMRoot).Path
    $llvmCandidates=@($llvmRootResolved,(Join-Path $llvmRootResolved 'bin')) | Where-Object {
        $candidate=$_
        @('clang.exe','lld-link.exe','llvm-nm.exe','llvm-readobj.exe' | Where-Object {!(Test-Path -LiteralPath (Join-Path $candidate $_) -PathType Leaf)}).Count -eq 0
    }
    if(@($llvmCandidates).Count -ne 1){throw 'LLVMRoot must identify exactly one bin directory containing clang, lld-link, llvm-nm and llvm-readobj.'}
    $llvm=@($llvmCandidates)[0]
    $nm=Join-Path $llvm 'llvm-nm.exe'
    $bloodVersion=(& $blood --version)
    if($LASTEXITCODE -ne 0 -or $bloodVersion -notmatch '^blood 0\.0\.30\b'){throw 'Expected Blood 0.0.30.'}
    Checked $git @('-C',$repo,'cat-file','-e',"$head^{commit}")
}
if($ExternalBuildParent){
    # Revalidate just before creation, not only before toolchain discovery.
    # Create the exact new child without -Force rather than reuse a raced path.
    $root=Resolve-BloodBuildRoot $BuildRoot $repo (Join-Path $PSScriptRoot 'build') $ExternalBuildParent
    $created=New-Item -ItemType Directory -Path $root -ErrorAction Stop
    if(!$created.PSIsContainer -or ($created.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){
        throw 'External BuildRoot creation did not produce an ordinary directory.'
    }
}
$native=Join-Path $root 'native'
$sidecars=Join-Path $native 'blood-sidecars'
$app=Join-Path $root 'app'
NewBuildDirectory (Join-Path $native '.cmake/api/v1/query')
NewBuildDirectory $sidecars
NewBuildDirectory $app
New-Item -ItemType File -Path (Join-Path $native '.cmake/api/v1/query/codemodel-v2') | Out-Null
$cfg=@('-S',$repo,'-B',$native,'-G','Ninja',"-DCMAKE_MAKE_PROGRAM=$ninja",
  '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_ARCHITECTURES=120','-DBLOOD_NATIVE_CANDIDATE=ON',
  "-DCMAKE_C_COMPILER=$clCmake","-DCMAKE_CXX_COMPILER=$clCmake","-DCMAKE_CUDA_COMPILER=$nvccCmake",
  "-DBLOOD_NATIVE_SIDECAR_DIR=$sidecars",'-DBASALT_PYTHON_ENV=OFF',
  '-DBUILD_TESTING=OFF','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON')
foreach($g in 'ADAPTER_PLAN','COMMON_SPEC','CONV_RESTORE','GGUF_PARSE','HOST_PLAN','MODEL_CONFIG','PLATFORM_MEMORY'){
    $cfg+="-DBLOOD_SOL_$g=ON"
}
# NVCC uses the validated Visual Studio developer PATH for its host compiler;
# an explicit CMake -ccbin path with spaces is not portable across CMake versions.
if((Get-Command cl.exe -ErrorAction Stop).Source -ine $cl){throw 'MSVC host compiler discovery changed.'}
Checked $cmake $cfg
# Fail before compilation if discovery ignored the requested native toolchain.
$cache=Get-Content -LiteralPath (Join-Path $native 'CMakeCache.txt')
foreach($pair in @(@('CMAKE_C_COMPILER',$cl),@('CMAKE_CXX_COMPILER',$cl),@('CMAKE_CUDA_COMPILER',$nvcc))){
    $rows=@($cache|Where-Object {$_ -match ('^'+[Regex]::Escape($pair[0])+':[^=]+=')})
    if($rows.Count -ne 1){throw "Missing unique compiler cache entry: $($pair[0])"}
    $configured=($rows[0] -split '=',2)[1]
    if([IO.Path]::GetFullPath($configured) -ine [IO.Path]::GetFullPath($pair[1])){throw "Configured compiler differs: $($pair[0])"}
}
$commands=Get-Content -LiteralPath (Join-Path $native 'compile_commands.json') -Raw|ConvertFrom-Json
if($ExpectedCompileCommands -gt 0 -and @($commands).Count -ne $ExpectedCompileCommands){throw 'Native compile-command count differs from required graph.'}
if($RequireAvxNeConvert -and @($commands|Where-Object {($_.file -replace '\\','/') -like '*/src/kernels/cpu/q2_avx2_ne.cpp'}).Count -ne 1){throw 'Required AVXNECONVERT native CPU translation unit missing.'}
$verify=Join-Path $PSScriptRoot 'm139-shared-engine/verify-native-candidate.py'
Checked $py @('-B',$verify,'--src',$repo,'--build',$native,'--commit',$head,'--out',(Join-Path $root 'source-provenance.json'))
if(!$BuildCpuArtifacts){
    Write-Output "Configure-only source graph: $native"
    return
}
# LLVM is for Blood C ABI and sidecar compilation only, never CMake discovery.
$env:BLOOD_CC=Join-Path $llvm 'clang.exe'
$env:Path="$llvm;$developerPath"
$components=Join-Path $root 'components'
NewBuildDirectory $components
$cacheRoot=Join-Path ([IO.Path]::GetTempPath()) ('blood-preview-'+[guid]::NewGuid().ToString('N'))
NewBuildDirectory $cacheRoot
$env:BLOOD_CACHE_DIR=Join-Path $cacheRoot 'compiler-cache'
$env:BLOOD_PKG_CACHE=Join-Path $cacheRoot 'package-cache'
function BuildSidecar([string]$name,[string]$package,[string]$entry,[string[]]$files,[string]$abi,[bool]$import){
    $dst=Join-Path $components $name
    NewBuildDirectory (Join-Path $dst 'src')
    CopyBuildFile (Join-Path $package 'package.blood') (Join-Path $dst 'package.blood')
    foreach($f in $files){
        $out=Join-Path (Join-Path $dst 'src') $f
        NewBuildDirectory (Split-Path $out -Parent)
        CopyBuildFile (Join-Path $package $f) $out
    }
    Push-Location $dst
    try {
        $header=Join-Path $dst "$name.h"
        Checked $blood @('--frozen','--db',(Join-Path $dst 'blood-store'),'check','--all-errors')
        Checked $blood @('--frozen','--db',(Join-Path $dst 'blood-store'),'build','--release','--emit','cdylib','--emit-header',$header,'-o',"$name.dll")
        $decl=[IO.File]::ReadAllText($header)
        foreach($row in @("extern uint8_t ${entry}(void);",'extern int32_t blood_thread_enter(void);','extern void blood_thread_leave(void);','extern int32_t blood_last_trap_code(void);')){
            if(!$decl.Contains($row)){throw "Generated ABI header differs: $name $row"}
        }
        $exports=@(& (Join-Path $llvm 'llvm-readobj.exe') --coff-exports "$name.dll")
        if($LASTEXITCODE -ne 0 -or !($exports -match ('^\s*Name:\s*'+[Regex]::Escape($entry)+'\s*$'))){throw "Missing stable export: $name"}
    } finally {Pop-Location}
    CopyBuildFile (Join-Path $dst "$name.dll") (Join-Path $app "$name.dll")
    if($import){
        CopyBuildFile (Join-Path $dst "$name.lib") (Join-Path $sidecars "$name.lib")
        CopyBuildFile (Join-Path $dst "$name.dll") (Join-Path $sidecars "$name.dll")
    }
}
$vision=Join-Path $PSScriptRoot 'm279-stq-vision-merge'
BuildSidecar 'm287_mmproj' (Join-Path $vision 'm287-mmproj') 'm287_blood_dispatch' @('main.blood','m287_mmproj_abi.c') 'm287_mmproj_abi.c' $true
BuildSidecar 'm299_video' (Join-Path $vision 'm299-video-routing') 'm299v_blood_dispatch' @('main.blood','m299_video_abi.cpp') 'm299_video_abi.cpp' $true
$files294=@('main.blood','m294_m150_abi.cpp','preprocess.cpp','preprocess_avx2.cpp','preprocess_internal.hpp','stb_image.h','basalt/vision/preprocess.hpp','basalt/platform/compiler.hpp')
BuildSidecar 'm294_m150' (Join-Path $vision 'm294-m150-routing') 'm294_blood_dispatch' $files294 'm294_m150_abi.cpp' $true
$m195=Join-Path $components 'm195-input'
NewBuildDirectory $m195
CopyBuildFile (Join-Path $PSScriptRoot 'm195-ln/package.blood') (Join-Path $m195 'package.blood')
CopyBuildFile (Join-Path $PSScriptRoot 'm195-ln/src/main.blood') (Join-Path $m195 'main.blood')
CopyBuildFile (Join-Path $PSScriptRoot 'm195-ln/src/m195_abi.c') (Join-Path $m195 'm195_abi.c')
BuildSidecar 'm195' $m195 'm195_blood_dispatch' @('main.blood','m195_abi.c') 'm195_abi.c' $false
$m193=Join-Path $components 'm193'
NewBuildDirectory (Join-Path $m193 'src')
CopyBuildFile (Join-Path $PSScriptRoot 'm193-lib/package.blood') (Join-Path $m193 'package.blood')
Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'm193-lib/src') -File -Filter '*.blood' |
    ForEach-Object { CopyBuildFile $_.FullName (Join-Path (Join-Path $m193 'src') $_.Name) }
Push-Location $m193
try {
    Checked $blood @('--frozen','--db',(Join-Path $m193 'blood-store'),'check','--all-errors')
    Checked $blood @('--frozen','--db',(Join-Path $m193 'blood-store'),'build','bbm5a.main','--emit','cdylib','--emit-header',(Join-Path $m193 'm193.h'),'--release','--opt','1','-o',(Join-Path $m193 'blood_m193.dll'))
} finally {Pop-Location}
$expectedHeader=([IO.File]::ReadAllText((Join-Path $PSScriptRoot 'm193-lib/m193.h'))).Replace("`r`n","`n")
$generatedHeader=([IO.File]::ReadAllText((Join-Path $m193 'm193.h'))).Replace("`r`n","`n")
if($expectedHeader -cne $generatedHeader){throw 'M193 generated ABI header differs from committed C declarations.'}
CopyBuildFile (Join-Path $m193 'blood_m193.dll') (Join-Path $app 'blood_m193.dll')
# Build the current committed B.2 tokenizer and its accepted Blood ABI wrappers.
# The original Qwen ignore_merges encoding mode stays in the adapter.
$appNative=Join-Path $app 'native'
$tokRoot=Join-Path $app 'tokenizer-source'
NewBuildDirectory $appNative
NewBuildDirectory $tokRoot
NewBuildDirectory (Join-Path $app 'src')
CopyBuildFile (Join-Path $PSScriptRoot 'app/package.blood') (Join-Path $app 'package.blood')
Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'app/src') -File |
    ForEach-Object {CopyBuildFile $_.FullName (Join-Path (Join-Path $app 'src') $_.Name)}
$archive=Join-Path $app 'tokenizer.tar'
$tokWrappers=@('m316_blood_merge_table','m317_blood_vocab_unspell','m324_blood_merges_parse')
$tokFlags=@('BLOOD_M316_MERGE_TABLE=1','BLOOD_M317_VOCAB_UNSPELL=1','BLOOD_M324_MERGES_PARSE=1')
$tokCpp=@('src/program/tokenizer/bpe.cpp','src/program/tokenizer/bpe_merge.cpp',
    'src/program/tokenizer/pretok_qwen35.cpp','src/program/tokenizer/pretok_glm4.cpp','src/program/tokenizer/pretok_cased.cpp',
    'src/program/tokenizer/unicode_flags.cpp','src/program/json_scan.cpp','src/models/deepseek41/tokenizer/pretok_joyai.cpp')
$tokCpp+=@($tokWrappers|ForEach-Object {"src/core/$_.cpp"})
Checked $git (@('-c','core.autocrlf=false','-c','core.eol=lf','-C',$repo,'archive','--format=tar','-o',$archive,$head,'include/basalt','src/program/tokenizer','src/program/json_scan.cpp','src/models/deepseek41/adapter.hpp','src/models/deepseek41/tokenizer/pretok_joyai.cpp')+
    @($tokWrappers|ForEach-Object {"src/core/$_.cpp"}))
Checked (Get-Command tar.exe -ErrorAction Stop).Source @('-xf',$archive,'-C',$tokRoot)
$tok=Join-Path $tokRoot 'src/program/tokenizer'
$cpp=@($tokCpp|ForEach-Object {Join-Path $tokRoot $_})+(Join-Path $app 'src/tokenizer_adapter.cpp')
$defines=@($tokFlags|ForEach-Object {"/D$_"})
Checked $cl (@('/nologo','/c','/std:c++20','/EHsc','/MD','/O2','/utf-8',"/I$tokRoot/include","/I$tokRoot/src","/I$tok","/Fo$appNative/")+$defines+$cpp)
$objs=@($cpp|ForEach-Object {Join-Path $appNative (([IO.Path]::GetFileNameWithoutExtension($_))+'.obj')})
Checked $lib (@('/nologo',"/OUT:$appNative/bb_qwen_tokenizer.lib")+$objs)
[ordered]@{source=$head;macros=$tokFlags;sources=($tokCpp+@('blood-engine/app/src/tokenizer_adapter.cpp'));
    compiler_sha256=(Get-FileHash -LiteralPath $cl).Hash.ToLowerInvariant();
    librarian_sha256=(Get-FileHash -LiteralPath $lib).Hash.ToLowerInvariant();
    library_sha256=(Get-FileHash -LiteralPath (Join-Path $appNative 'bb_qwen_tokenizer.lib')).Hash.ToLowerInvariant()} |
    ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $app 'tokenizer-build.json') -Encoding utf8
CopyBuildFile (Join-Path $sidecars 'm299_video.lib') (Join-Path $appNative 'm299_video.lib')
$verifyFrontend=Join-Path $PSScriptRoot 'verify-frontend-source.py'
$frontendPre=Join-Path $root 'frontend-source-pre.json'
Checked $py @('-B',$verifyFrontend,'--repo',$repo,'--commit',$head,'--snapshot',$app,'--blood-exe',$blood,'--llvm-nm',$nm,'--out',$frontendPre)
Push-Location $app
try {
    Checked $blood @('--frozen','--db',(Join-Path $app 'blood-store'),'check')
    Checked $blood @('--frozen','--db',(Join-Path $app 'blood-store'),'build','bbm5a.main','--release','--opt','1','-o',(Join-Path $app 'blood-basalt.exe'))
} finally {Pop-Location}
Checked $py @('-B',$verifyFrontend,'--repo',$repo,'--commit',$head,'--snapshot',$app,'--blood-exe',$blood,'--llvm-nm',$nm,'--before',$frontendPre,'--llvm-readobj',(Join-Path $llvm 'llvm-readobj.exe'),'--out',(Join-Path $root 'frontend-source-post.json'))
Checked $py @('-B',$verify,'--src',$repo,'--build',$native,'--commit',$head,'--require-sidecars','--out',(Join-Path $root 'source-provenance-with-sidecars.json'))
if($BuildBridge){
    $env:Path=$developerPath
    if((Get-Command cl.exe -ErrorAction Stop).Source -ine $cl){throw 'MSVC host compiler discovery changed before native build.'}
    Checked $cmake @('--build',$native,'--target','bb88_bridge','blood-video-prep','--parallel',"$Jobs")
    CopyBuildFile (Join-Path $native 'blood-bin/bb88_bridge.dll') (Join-Path $app 'bb88_bridge.dll')
    CopyBuildFile (Join-Path $native 'blood-bin/blood-video-prep.exe') (Join-Path $app 'blood-video-prep.exe')
}
$artifacts=@(Get-ChildItem -LiteralPath $app -File | Where-Object Extension -in '.exe','.dll' |
    ForEach-Object {[ordered]@{name=$_.Name;bytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()}})
[ordered]@{source=$head;nativeBridgeBuilt=[bool]$BuildBridge;scope='compile-only; media pipeline closure and packaged real-GPU validation outstanding';artifacts=$artifacts} |
    ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 (Join-Path $root 'artifact-manifest.json')
Write-Warning 'Not a release: legacy media pipeline dependencies are not built here; no actual inference has run.'
