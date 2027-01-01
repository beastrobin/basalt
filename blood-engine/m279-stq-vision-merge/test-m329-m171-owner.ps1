param([Parameter(Mandatory=$true)][string]$RoutingDll,[Parameter(Mandatory=$true)][string]$RoutingLib,[Parameter(Mandatory=$true)][string]$Output,[string]$BloodExe='blood.exe',[string]$Clang='clang.exe',[string]$Clangxx='clang++.exe',[string]$Nm='llvm-nm.exe')
# Isolated test-only build of current M171 Blood source, actual C/native owner,
# existing routing DLL and real tiny GENI marshaller; deterministic synthetic encoder.
# This output must never be assembled into a portable runtime package.
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Output){throw 'fresh test-only output required'}
New-Item -ItemType Directory $Output|Out-Null;$Output=(Resolve-Path $Output).Path
$root=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$RoutingDll=(Resolve-Path -LiteralPath $RoutingDll).Path;$RoutingLib=(Resolve-Path -LiteralPath $RoutingLib).Path
$env:CUDA_VISIBLE_DEVICES='-1';$env:BLOOD_CC=$Clang
@('LAYERNORM','GELU','SOFTMAX','ROPE_TABLE','ROPE_ROTATION','POS_INTERP','RESIDUAL','MERGE','LAYOUT','HEAD_SCATTER','Q_GATHER','QKV_BIAS','INJECT_NAN') | ForEach-Object {[Environment]::SetEnvironmentVariable("BLOOD_M263_$_",$null,'Process')}
[Environment]::SetEnvironmentVariable('BLOOD_M244_GRAPH',$null,'Process')
function ck {if($LASTEXITCODE){throw "command failed $LASTEXITCODE"}}
$stage=Join-Path $Output 'host';$run=Join-Path $Output 'run';$shim=Join-Path $Output 'shim'
New-Item -ItemType Directory "$stage/src","$run/src",$shim -Force | Out-Null
Copy-Item -LiteralPath "$PSScriptRoot/host/package.blood" -Destination "$stage/package.blood"
Copy-Item -LiteralPath "$PSScriptRoot/host/main.blood","$PSScriptRoot/host/m263_host_abi.c" -Destination "$stage/src"
# Same two-pass host entry binding as build-media-closure, only the tiny host module.
Push-Location $stage
try {
    $savedPreference=$ErrorActionPreference
    try {
        $ErrorActionPreference='Continue'
        & $BloodExe build --release --emit cdylib -o m263_host.dll > "$stage/first-pass.log" 2>&1
        $rc=$LASTEXITCODE
    } finally {$ErrorActionPreference=$savedPreference}
    $first=Get-Content -LiteralPath "$stage/first-pass.log" -Raw
    if($rc -eq 0 -or $first -notmatch 'ENTRY_HASH'){throw 'unexpected host first pass'}
    $hashes=[Collections.Generic.HashSet[string]]::new()
    foreach($f in (Get-ChildItem -LiteralPath "$stage/.blood" -Recurse -Force -File -Filter '*.o')){
        foreach($line in (& $Nm --defined-only $f.FullName 2>$null)){
            if($line -match 'blood\$bbm263h_bbm263h\.main\$([0-9a-fA-F]+)'){$null=$hashes.Add($Matches[1])}
        }
    }
    if($hashes.Count -ne 1){throw "host entry count $($hashes.Count)"}
    $abi="$stage/src/m263_host_abi.c";[IO.File]::WriteAllText($abi,([IO.File]::ReadAllText($abi)).Replace('ENTRY_HASH',@($hashes)[0]))
    & $BloodExe build --release --emit cdylib -o m263_host.dll;ck
} finally {Pop-Location}
Copy-Item -LiteralPath $RoutingDll -Destination "$run/m294_m150.dll"
Copy-Item -LiteralPath $RoutingLib -Destination "$run/m294_m150.lib"
Copy-Item -LiteralPath "$stage/m263_host.dll","$stage/m263_host.lib" -Destination $run
& $Clangxx -std=c++20 -O1 -shared -D_CRT_SECURE_NO_WARNINGS "-I$root/include" "-I$root/src" "-I$root/src/vision" "$PSScriptRoot/src/m263_pipeline.cpp" "$PSScriptRoot/m329_m171_owner_fixture.cpp" "$run/m294_m150.lib" "$run/m263_host.lib" -o "$run/m161_pipeline.dll";ck
foreach($file in @('m171_vision.blood','m171_pipeline.c','stb_decode.c','stb_image.h')){
    Copy-Item -LiteralPath "$root/blood-engine/app/src/$file" -Destination "$run/src"
}
Copy-Item -LiteralPath "$PSScriptRoot/m329_m171_fixture_api.c" -Destination "$run/src"
Copy-Item -LiteralPath "$PSScriptRoot/m329_m171_blood_test.blood" -Destination "$run/src/main.blood"
@"
Package {
    name:"bbm5a"
    version:"0.1.0"
    src:"src"
    entry:"bbm5a.main"
    ffi: Ffi {
      symbols:["bb_m171_*","bb_m169_decode_checked","bb_m329_*"],
      windows: Link {
        libs:[],
        c_sources:["src/m171_pipeline.c","src/stb_decode.c","src/m329_m171_fixture_api.c"],
      },
    },
}
"@ | Set-Content -Encoding UTF8 "$run/package.blood"
Push-Location $run
try {
    & $BloodExe --db "$run/store" check --all-errors;ck
    & $BloodExe --db "$run/store" build bbm5a.main --release --opt 1 -o "$run/test.exe";ck
    & "$run/test.exe";ck
} finally {Pop-Location}
# Test first-use missing/partial export/concurrent retries in a separate process.
Copy-Item -LiteralPath "$run/m294_m150.dll","$run/m263_host.dll" -Destination $shim
'__declspec(dllexport) long long m161_vision_open(const char*p,int n){return 0;}' | Set-Content -LiteralPath "$shim/wrong.c" -Encoding ascii
& $Clang -shared "$shim/wrong.c" -o "$shim/wrong.dll";ck
& $Clang -O1 -c "$root/blood-engine/app/src/m171_pipeline.c" -o "$shim/m171.obj";ck
& $Clangxx -std=c++20 -O1 "$PSScriptRoot/m329_m171_shim_test.cpp" "$shim/m171.obj" -o "$shim/test.exe";ck
Push-Location $shim
try { & "$shim/test.exe" "$shim/wrong.dll" "$run/m161_pipeline.dll";ck } finally {Pop-Location}
