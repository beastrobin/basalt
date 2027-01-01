# Actual native open_pack comparison using CPU-only synthetic metadata files.
# No model, weight download, device execution, or native full-engine build.
param(
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][string]$Clang,
    [Parameter(Mandatory=$true)][string]$CudaInclude,
    [Parameter(Mandatory=$true)][string]$Python,
    [string]$Baseline = '0ab2a6e2c8dcda45ac2fb91140249e3aefc871d2'
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw 'Output must be new' }
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
New-Item -ItemType Directory -Path $Output | Out-Null
$out = (Resolve-Path -LiteralPath $Output).Path
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:BLOOD_M203_BLOOD_PACK = '0'
$env:BLOOD_M204_BLOOD_JSON = '0'
$flags = @('-std=c++20','-O1','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN','-D_CRT_SECURE_NO_WARNINGS')
$inc = @('-I', (Join-Path $root 'include'), '-I', (Join-Path $root 'src'),
         '-I', $CudaInclude, '-I', (Join-Path $CudaInclude 'cccl'))
$src = @(
 'blood-engine/m193-lib/mf61_pack_preflight_test.cpp',
 'blood-engine/m193-lib/m193_cuda_stubs.cpp',
 'src/core/model_file.cpp','src/core/m203_blood_pack.cpp','src/core/m204_blood_json.cpp',
 'src/artifact/gguf_file.cpp','src/artifact/gguf_split.cpp','src/platform/file.cpp',
 'src/platform/memory.cpp','src/platform/memory_advise.cpp','src/platform/memory_available.cpp',
 'src/platform/system.cpp','src/platform/process.cpp','src/platform/log.cpp',
 'src/platform/direct_file.cpp','src/platform/mapped_file.cpp')
$objs = @()
$i = 0
foreach ($s in $src) {
    $obj = Join-Path $out "common$i.obj"
    & $Clang @flags @inc -c (Join-Path $root $s) -o $obj
    if ($LASTEXITCODE -ne 0) { throw "compile failed: $s" }
    $objs += $obj
    $i++
}
$gguf = Join-Path $out 'gguf_reader.obj'
& $Clang @flags @inc '-Dmain=gguf_reader_tool_main' -c (Join-Path $root 'src/artifact/gguf_reader.cpp') -o $gguf
if ($LASTEXITCODE -ne 0) { throw 'gguf reader failed' }
$objs += $gguf
$stockSrc = Join-Path $out 'baseline-pack.cpp'
& $Python -B -c 'import pathlib,subprocess,sys; pathlib.Path(sys.argv[3]).write_bytes(subprocess.check_output(["git","-C",sys.argv[1],"show",sys.argv[2]+":src/models/ernie55/pack.cpp"]))' $root $Baseline $stockSrc
if ($LASTEXITCODE -ne 0) { throw 'baseline source extraction failed' }
$fixed = Join-Path $out 'pack-fixed.exe'
$baselineExe = Join-Path $out 'pack-baseline.exe'
foreach ($arm in @(@((Join-Path $root 'src/models/ernie55/pack.cpp'), $fixed),
                    @($stockSrc, $baselineExe))) {
    $obj = $arm[1] + '.obj'
    & $Clang @flags @inc -c $arm[0] -o $obj
    if ($LASTEXITCODE -ne 0) { throw 'pack compile failed' }
    & $Clang @objs $obj -o $arm[1] -lgdi32 -ldxgi -ladvapi32 -luser32 -ldwmapi
    if ($LASTEXITCODE -ne 0) { throw 'pack link failed' }
}
& $Python -B (Join-Path $PSScriptRoot 'test_mf61_pack_preflight.py') --exe $fixed --stock $baselineExe --out (Join-Path $out 'cases')
if ($LASTEXITCODE -ne 0) { throw 'native pack fixture test failed' }
# Actual consumer syntax in all three compile gates; no device invocation.
foreach ($mode in @('OFF','ON','ZERO')) {
    $defs = @()
    if ($mode -ne 'OFF') {
        $n = if ($mode -eq 'ON') { 1 } else { 0 }
        $defs = @("-DBLOOD_MF61_ERNIE55_DSPARK_HOST=$n","-DBLOOD_MF41_ERNIE55_PACK_LOADER_METADATA=$n")
    }
    foreach ($s in @('src/models/ernie55/pack.cpp','src/models/ernie55/dspark.cpp','src/models/ernie55/dspark_draft.cpp')) {
        & $Clang @flags @inc @defs '-DBASALT_CUDA_CC=120' '-fsyntax-only' (Join-Path $root $s)
        if ($LASTEXITCODE -ne 0) { throw "syntax failed: $mode $s" }
        Write-Output "$mode $s PASS"
    }
}
Get-FileHash -LiteralPath $fixed,$baselineExe,(Join-Path $out 'cases/report.json')
