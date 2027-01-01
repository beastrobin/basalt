# Reproducible Windows x64 CPU media support build. This does NOT build the
# inference/CUDA engine or load weights. No reused DLLs, prebuilt objects,
# private drive/user paths or previous build directory. Build into new output.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [string]$BloodExe,
    [string]$BloodStdStore=$env:BLOOD_STD_STORE,
    [string]$LlvmRoot,
    [string]$BasaltRoot
)
$ErrorActionPreference='Stop'
if (-not $env:OS -or $env:OS -ne 'Windows_NT') { throw 'Media support closure currently requires Windows x64' }
$cp=Split-Path -Parent $PSScriptRoot
if (!$BasaltRoot) { $BasaltRoot=Split-Path -Parent $cp }
$BasaltRoot=(Resolve-Path -LiteralPath $BasaltRoot).Path
if (!$BloodExe) { $BloodExe=(Get-Command blood.exe -ErrorAction Stop).Source }
if (!$LlvmRoot) {
    $c=Get-Command clang++.exe -ErrorAction SilentlyContinue
    if ($c) { $LlvmRoot=Split-Path -Parent $c.Source }
    else { $LlvmRoot=Join-Path $env:ProgramFiles 'LLVM/bin' }
}
$BloodExe=(Resolve-Path -LiteralPath $BloodExe).Path
if(!$BloodStdStore -or !(Test-Path -LiteralPath $BloodStdStore -PathType Container)){throw 'Specify the matching BloodStdStore.'}
$BloodStdStore=(Resolve-Path -LiteralPath $BloodStdStore).Path
$LlvmRoot=(Resolve-Path -LiteralPath $LlvmRoot).Path
$clangxx=Join-Path $LlvmRoot 'clang++.exe'
$clang=Join-Path $LlvmRoot 'clang.exe'
$nm=Join-Path $LlvmRoot 'llvm-nm.exe'
$readobj=Join-Path $LlvmRoot 'llvm-readobj.exe'
foreach ($t in @($clangxx,$clang,$nm,$readobj)) { if (!(Test-Path -LiteralPath $t -PathType Leaf)) { throw "Missing required LLVM tool: $(Split-Path -Leaf $t)" } }
$version=& $BloodExe --version
if ($LASTEXITCODE -ne 0 -or $version -notmatch '^blood 0\.0\.30') { throw 'Expected Blood 0.0.30' }
$llvmVersion=& $clangxx --version
if ($LASTEXITCODE -ne 0 -or (($llvmVersion -join "\n") -notmatch 'x86_64-pc-windows-msvc')) { throw 'Expected x64 Windows MSVC-target LLVM toolchain' }
$out=[IO.Path]::GetFullPath($OutputDir)
if (Test-Path -LiteralPath $out) { throw 'OutputDir must not exist; stale binaries are never consumed' }
$runtime=Join-Path $out 'runtime'
$objects=Join-Path $out 'objects'
$generated=Join-Path $out 'generated'
$modules=Join-Path $out 'modules'
foreach ($d in @($out,$runtime,$objects,$generated,$modules)) { New-Item -ItemType Directory -Path $d -Force|Out-Null }

$manifest=[ordered]@{schema=2;status='building';scope='Windows-x64 CPU media modules only; no weights or CUDA';blood=($version -join ' ');llvm=$llvmVersion[0];source_files=[ordered]@{};artifacts=[ordered]@{};modules=[ordered]@{};generated=[ordered]@{}}
function Save-Manifest { $manifest|ConvertTo-Json -Depth 10|Set-Content -LiteralPath (Join-Path $out 'media-closure.json') -Encoding utf8 }
function Need-Source([string]$root,[string]$rel,[string]$role) {
    $f=Join-Path $root $rel
    if (!(Test-Path -LiteralPath $f -PathType Leaf)) { throw "MEDIA_UNSUPPORTED_MISSING_SOURCE: $role/$rel" }
    $tag="$role/$($rel.Replace('\','/'))"
    $manifest.source_files[$tag]=(Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash
    return $f
}
function Record-Artifact([string]$f) {
    if (!(Test-Path -LiteralPath $f -PathType Leaf)) { throw "MEDIA_UNSUPPORTED_ARTIFACT_MISSING: $(Split-Path -Leaf $f)" }
    $manifest.artifacts[(Split-Path -Leaf $f)]=[ordered]@{sha256=(Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash;bytes=(Get-Item -LiteralPath $f).Length}
}
function Invoke-Checked([string]$exe,[string[]]$args2,[string]$label) {
    & $exe @args2
    if ($LASTEXITCODE -ne 0) { throw "MEDIA_UNSUPPORTED_BUILD_FAILED: $label (exit $LASTEXITCODE)" }
}
function Assert-Exports([string]$dll,[string[]]$symbols) {
    $rows=& $readobj --coff-exports $dll
    if ($LASTEXITCODE -ne 0) { throw "MEDIA_UNSUPPORTED_EXPORT_INSPECTION: $(Split-Path -Leaf $dll)" }
    $exports=@($rows|ForEach-Object { if ($_ -match '^\s*Name:\s*(\S+)\s*$') {$Matches[1]} })
    foreach ($symbol in $symbols) {
        if ($symbol -notin $exports) { throw "MEDIA_UNSUPPORTED_EXPORT_MISSING: $(Split-Path -Leaf $dll):$symbol" }
    }
    return $exports
}
# Original package sources; m217 uses its nested src, all others use root
# main.blood/ABI. m294 includes its own frozen preprocessing sources/headers.
$catalog=@(
 @{id='m202_ln';dir='m202-blood-ln-gelu/ln';entry='m202ln_blood_dispatch';abi='m202_ln_abi.c';exports=@('m202_ln')},
 @{id='m202_gelu';dir='m202-blood-ln-gelu/gelu';entry='m202gelu_blood_dispatch';abi='m202_gelu_abi.c';exports=@('m202_gelu')},
 @{id='m212_table';dir='m212-blood-rope-graph/table';entry='m212table_blood_dispatch';abi='m212_table_abi.c';exports=@('m212_table')},
 @{id='m212_rotation';dir='m212-blood-rope-graph/rot';entry='m212rot_blood_dispatch';abi='m212_rot_abi.c';exports=@('m212_rot')},
 @{id='m212_pos';dir='m212-blood-rope-graph/pos';entry='m212pos_blood_dispatch';abi='m212_pos_abi.c';exports=@('m212_pos')},
 @{id='m217_sm';dir='m217-blood-softmax';src='src/';entry='m217sm_blood_dispatch';abi='m217_sm_abi.c';exports=@('m217_softmax')},
 @{id='m223_residual';dir='m223-blood-residual-merge/res';entry='m223res_blood_dispatch';abi='m223_res_abi.c';exports=@('m223_residual')},
 @{id='m223_merge';dir='m223-blood-residual-merge/mrg';entry='m223mrg_blood_dispatch';abi='m223_mrg_abi.c';exports=@('m223_merge')},
 @{id='m227_layout';dir='m227-blood-tensor-layout/lay';entry='m227lay_blood_dispatch';abi='m227_lay_abi.c';exports=@('m227_layout')},
 @{id='m229_hs';dir='m229-blood-head-transpose/hs';entry='m229hs_blood_dispatch';abi='m229_hs_abi.c';exports=@('m229_head_scatter')},
 @{id='m235_qg';dir='m235-blood-q-gather/qg';entry='m235qg_blood_dispatch';abi='m235_qg_abi.c';exports=@('m235_q_gather')},
 @{id='m239_qb';dir='m239-blood-qkv-bias/qb';entry='m239qb_blood_dispatch';abi='m239_qb_abi.c';exports=@('m239_qkv_bias')},
 @{id='m244_graph';dir='m279-stq-vision-merge/graph';entry='m244_blood_dispatch';abi='m244_graph_abi.c';exports=@('m244_run_encode','m244_set_context','m244_set_ophooks','m244_set_gemm')},
 @{id='m263_host';dir='m279-stq-vision-merge/host';entry='m263_blood_dispatch';abi='m263_host_abi.c';exports=@('m263_geni_marshal','m263_ctx_dims','m263_set_geni','m263_set_ctx')},
 @{id='m287_mmproj';dir='m279-stq-vision-merge/m287-mmproj';entry='m287_blood_dispatch';abi='m287_mmproj_abi.c';exports=@('m287_mmproj_parse')},
 @{id='m294_m150';dir='m279-stq-vision-merge/m294-m150-routing';entry='m294_blood_dispatch';abi='m294_m150_abi.cpp';extras=@('preprocess.cpp','preprocess_avx2.cpp','preprocess_internal.hpp','stb_image.h','basalt/vision/preprocess.hpp','basalt/platform/compiler.hpp');exports=@('m294_open','m294_close','m294_handle_reset','m294_set_budget','m294_m150_run_c','m294_image_count','m294_max_images','m294_max_image_bytes','m294_seq_count','m294_seq_get')},
 @{id='m299_video';dir='m279-stq-vision-merge/m299-video-routing';entry='m299v_blood_dispatch';abi='m299_video_abi.cpp';exports=@('m299v_window_order_c','m299v_sample_frames_c','m299v_windows_n')}
)
$commonBasalt=@('src/vision/preprocess.cpp','src/vision/preprocess_avx2.cpp','src/vision/gemm_cpu.cpp','src/vision/mmproj.cpp','src/vision/cpu_pool.cpp','src/core/model_file.cpp','src/platform/file.cpp','src/platform/mapped_file.cpp','src/platform/cpu.cpp','src/platform/memory.cpp','src/platform/memory_advise.cpp','src/platform/log.cpp','src/platform/direct_file.cpp','src/artifact/gguf_file.cpp','src/artifact/gguf_split.cpp','src/artifact/dequant.cpp','src/models/builtin.cpp','src/models/registry_table.cpp')
$commonCp=@('m279-stq-vision-merge/src/m263_encoder_cpu.cpp','m150-vision-bridge/src/m150_bridge.cpp','m152-vision-encoder/src/m152_stubs.cpp')
# Resolve source closure before compilation, not after 16 successful modules.
try {
    foreach ($m in $catalog) {
        $prefix=if ($m.src) {$m.src} else {''}
        $null=Need-Source $cp "$($m.dir)/package.blood" 'blood-engine'
        $null=Need-Source $cp "$($m.dir)/$($prefix)main.blood" 'blood-engine'
        $null=Need-Source $cp "$($m.dir)/$prefix$($m.abi)" 'blood-engine'
        foreach ($f in $m.extras) { $null=Need-Source $cp "$($m.dir)/$f" 'blood-engine' }
    }
    # Main may have the same ModelFile TU with its Blood host opt-ins wired.
    # Link the genuine matching wrappers, never substitute CP's older TU or
    # stub success. They load Main's blood_m193.dll only under named opt-ins.
    $modelFile=Need-Source $BasaltRoot 'src/core/model_file.cpp' 'basalt'
    $mfText=[IO.File]::ReadAllText($modelFile)
    $manifest.optional_external=[ordered]@{}
    foreach ($dep in @(
        @{header='m203_blood_pack.hpp';src='src/core/m203_blood_pack.cpp';env='BLOOD_M203_BLOOD_PACK';symbol='m203_basalt_header'},
        @{header='m204_blood_json.hpp';src='src/core/m204_blood_json.cpp';env='BLOOD_M204_BLOOD_JSON';symbol='m204_parse_json'}
    )) {
        if ($mfText.Contains($dep.header)) {
            $null=Need-Source $BasaltRoot ("include/basalt/core/"+$dep.header) 'basalt'
            $null=Need-Source $BasaltRoot $dep.src 'basalt'
            $commonBasalt+= $dep.src
            $manifest.optional_external[$dep.env]=[ordered]@{required_if_enabled='matching blood_m193.dll from same engine build';export=$dep.symbol;shipped_by_this_media_build=$false}
        }
    }
    foreach ($f in ($commonBasalt+@('src/artifact/gguf_reader.cpp','src/vision/gemm_cpu_avx512.cpp'))) { $null=Need-Source $BasaltRoot $f 'basalt' }
    foreach ($f in ($commonCp+@('m279-stq-vision-merge/src/m263_pipeline.cpp','m279-stq-vision-merge/src/m263_host.cpp','m279-stq-vision-merge/m294_routing_concurrency_test.cpp','m279-stq-vision-merge/m299_video_routing_test.cpp','m279-stq-vision-merge/m328_lifecycle_test.cpp','m279-stq-vision-merge/media_fixture.hpp'))) { $null=Need-Source $cp $f 'blood-engine' }
    # The old M152 source explicitly used an empty registry for the vision-
    # only binary. Generate it directly: no dependency on any build/ tree,
    # prior generated header, model adapter, or LLM registration.
    $incfile=Join-Path $generated 'builtin_models.inc'
    [IO.File]::WriteAllText($incfile,"// Vision-only registry: no LLM adapter registrations.`n")
    $manifest.generated['builtin_models.inc']=(Get-FileHash -LiteralPath $incfile).Hash
    Save-Manifest
} catch { $manifest.status='unsupported';$manifest.error=$_.Exception.Message;Save-Manifest;throw }

function Build-Module($m) {
    $name=$m.id;$stage=Join-Path $modules $name;$src=Join-Path $stage 'src'
    New-Item -ItemType Directory -Force -Path $src|Out-Null
    $prefix=if ($m.src) {$m.src} else {''}
    Copy-Item -LiteralPath (Need-Source $cp "$($m.dir)/package.blood" 'blood-engine') -Destination $stage
    foreach ($f in @('main.blood',$m.abi)) {
        Copy-Item -LiteralPath (Need-Source $cp "$($m.dir)/$prefix$f" 'blood-engine') -Destination $src
    }
    foreach ($f in $m.extras) {
        $to=Join-Path $src $f;New-Item -ItemType Directory -Force -Path (Split-Path -Parent $to)|Out-Null
        Copy-Item -LiteralPath (Need-Source $cp "$($m.dir)/$f" 'blood-engine') -Destination $to
    }
    $header=Join-Path $stage "$name.h"
    Push-Location $stage
    try {
        Invoke-Checked $BloodExe @('--frozen','--db',(Join-Path $stage 'blood-store'),'check','--all-errors') "$name Blood check"
        Invoke-Checked $BloodExe @('--frozen','--db',(Join-Path $stage 'blood-store'),'build','--release','--emit','cdylib','--emit-header',$header,'-o',"$name.dll") "$name stable Blood build"
        $decl=[IO.File]::ReadAllText($header)
        foreach ($row in @("extern uint8_t $($m.entry)(void);",'extern int32_t blood_thread_enter(void);','extern void blood_thread_leave(void);','extern int32_t blood_last_trap_code(void);')) {
            if (!$decl.Contains($row)) { throw "MEDIA_UNSUPPORTED_HEADER: $name $row" }
        }
    } finally { Pop-Location }
    $dll=Join-Path $stage "$name.dll";$lib=Join-Path $stage "$name.lib"
    $required=@($m.exports)+@($m.entry)
    $exports=Assert-Exports $dll $required
    foreach ($file in @($dll,$lib)) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "MEDIA_UNSUPPORTED_IMPORT_LIB: $name" }
        Copy-Item -LiteralPath $file -Destination $runtime
        Record-Artifact (Join-Path $runtime (Split-Path -Leaf $file))
    }
    $manifest.modules[$name]=[ordered]@{stable_entry=$m.entry;header_sha256=(Get-FileHash -LiteralPath $header).Hash;required_exports=$required;actual_exports=@($exports);abi_source=$m.abi;build='fresh stable export'}
    Save-Manifest
    Write-Output "Built media module $name"
}
$oldPath=$env:Path;$oldCc=$env:BLOOD_CC;$oldCuda=$env:CUDA_VISIBLE_DEVICES
try {
    $env:Path="$env:SystemRoot/System32;$LlvmRoot;$oldPath"
    $env:BLOOD_CC=$clang
    $env:BLOOD_STD_STORE=$BloodStdStore
    $env:BLOOD_TOOLCHAIN='local';$env:BLOOD_TOOLCHAIN_AUTO='0';$env:BLOOD_OFFLINE='1'
    $cacheRoot=Join-Path ([IO.Path]::GetTempPath()) ('blood-media-'+[guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $cacheRoot|Out-Null
    $env:BLOOD_CACHE_DIR=Join-Path $cacheRoot 'compiler-cache';$env:BLOOD_PKG_CACHE=Join-Path $cacheRoot 'package-cache'
    $env:CUDA_VISIBLE_DEVICES='-1'
    foreach ($m in $catalog) { Build-Module $m }
    # Common C++ CPU objects, compiled once and linked to both endpoints.
    $vision=Join-Path $BasaltRoot 'src/vision'
    $inc=@('-I',(Join-Path $BasaltRoot 'include'),'-I',(Join-Path $BasaltRoot 'src'),'-I',$vision,'-I',(Join-Path $PSScriptRoot 'src'),'-I',$generated)
    $baseFlags=@('-std=c++20','-O2','-mavx2','-mfma','-mf16c','-DBLOOD_M287_MMPROJ_BLOOD')+$inc
    $common=@()
    foreach ($f in $commonBasalt) { $common+=Need-Source $BasaltRoot $f 'basalt' }
    foreach ($f in $commonCp) { $common+=Need-Source $cp $f 'blood-engine' }
    $objList=@();$counter=0
    foreach ($f in $common) {
        $counter++;$obj=Join-Path $objects ('o'+$counter+'-'+[IO.Path]::GetFileNameWithoutExtension($f)+'.obj')
        Invoke-Checked $clangxx ($baseFlags+@('-c',$f,'-o',$obj)) "CPU common TU $([IO.Path]::GetFileName($f))"
        $objList+=$obj
    }
    $gg=Need-Source $BasaltRoot 'src/artifact/gguf_reader.cpp' 'basalt';$ggobj=Join-Path $objects 'gguf_reader.obj'
    Invoke-Checked $clangxx (@('-std=c++20','-O2','-c','-Dmain=gguf_reader_tool_main')+$inc+@($gg,'-o',$ggobj)) 'gguf_reader'
    $objList+=$ggobj
    $gemm=Need-Source $BasaltRoot 'src/vision/gemm_cpu_avx512.cpp' 'basalt';$gobj=Join-Path $objects 'gemm_cpu_avx512.obj'
    # Runtime-dispatched EVEX CPU object only. No BF16 model loading.
    Invoke-Checked $clangxx (@('-std=c++20','-O2','-mavx512f','-mavx512bw','-mavx512dq','-mavx512vl','-mavx512bf16','-mavxneconvert','-c')+$inc+@($gemm,'-o',$gobj)) 'runtime-gated AVX512 CPU GEMM'
    $objList+=$gobj
    $links=@('m244_graph.lib','m263_host.lib','m287_mmproj.lib','m294_m150.lib'|ForEach-Object {Join-Path $runtime $_})+@('-lpsapi','-ladvapi32','-ldxgi')
    $pipeline=Need-Source $cp 'm279-stq-vision-merge/src/m263_pipeline.cpp' 'blood-engine'
    $pipelineObj=Join-Path $objects 'm263_pipeline.obj'
    Invoke-Checked $clangxx ($baseFlags+@('-c',$pipeline,'-o',$pipelineObj)) 'm263_pipeline CPU TU'
    $dll=Join-Path $runtime 'm263_pipeline.dll'
    Invoke-Checked $clangxx (@('-shared',$pipelineObj)+$objList+$links+@('-o',$dll)) 'm263_pipeline CPU link'
    $required=@('m161_vision_open','m161_vision_info','m161_vision_encode','m161_vision_close','m161_vision_set_budget','m161_vision_align','m161_vision_image_count','m263_handle_count','m171_vision_encode_patches','m195_vision_stats','m263_vision_stats')
    $actualPipelineExports=Assert-Exports $dll $required
    $manifest.pipeline_exports=[ordered]@{required=@($required);actual=@($actualPipelineExports)}
    Record-Artifact $dll
    foreach ($alias in @('m161_pipeline.dll','m171_pipeline.dll')) {
        Copy-Item -LiteralPath $dll -Destination (Join-Path $runtime $alias)
        Record-Artifact (Join-Path $runtime $alias)
    }
    $hostSrc=Need-Source $cp 'm279-stq-vision-merge/src/m263_host.cpp' 'blood-engine'
    $hostObj=Join-Path $objects 'm263_host.obj'
    Invoke-Checked $clangxx ($baseFlags+@('-c',$hostSrc,'-o',$hostObj)) 'm263_host CPU TU'
    $hostExe=Join-Path $runtime 'm263-host.exe'
    Invoke-Checked $clangxx (@($hostObj)+$objList+$links+@('-o',$hostExe)) 'm263-host CPU link'
    Record-Artifact $hostExe
    # Compile the exact existing model-free camera/video routing consumers.
    foreach ($t in @(@{src='m294_routing_concurrency_test.cpp';lib='m294_m150.lib'},@{src='m299_video_routing_test.cpp';lib='m299_video.lib'},@{src='m328_lifecycle_test.cpp';lib='m294_m150.lib'})) {
        $f=Need-Source $cp "m279-stq-vision-merge/$($t.src)" 'blood-engine'
        $exe=Join-Path $runtime ([IO.Path]::GetFileNameWithoutExtension($t.src)+'.exe')
        Invoke-Checked $clangxx @('-std=c++20','-O2',$f,(Join-Path $runtime $t.lib),'-o',$exe) $t.src
        Record-Artifact $exe
    }
    # Capture linker-emitted import libraries too (MSVC target may emit one
    # for an exporting EXE). Runtime manifests must account for every file.
    foreach ($file in (Get-ChildItem -LiteralPath $runtime -File)) {
        Record-Artifact $file.FullName
    }
    $manifest.status='built'
    Save-Manifest
    Write-Output 'MEDIA_CLOSURE_BUILT: all 17 fresh modules + CPU pipeline/host + routing tests'
} catch {
    $manifest.status='unsupported';$manifest.error=$_.Exception.Message;Save-Manifest
    throw
} finally {
    $env:Path=$oldPath;$env:BLOOD_CC=$oldCc;$env:CUDA_VISIBLE_DEVICES=$oldCuda
}
