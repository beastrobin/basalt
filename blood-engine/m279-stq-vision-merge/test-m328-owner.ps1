param([Parameter(Mandatory=$true)][string]$RoutingDll,[Parameter(Mandatory=$true)][string]$RoutingLib,[Parameter(Mandatory=$true)][string]$Output,[string]$Clang='clang.exe',[string]$Clangxx='clang++.exe',[string]$Python='python')
# Test-only owner fixture: actual pipeline source + controlled model/encoder
# stubs, never put its m161_pipeline.dll into a portable runtime package.
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Output){throw 'fresh, separate test output required'}
New-Item -ItemType Directory $Output|Out-Null;$Output=(Resolve-Path $Output).Path
$root=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$env:CUDA_VISIBLE_DEVICES='-1'
@('LAYERNORM','GELU','SOFTMAX','ROPE_TABLE','ROPE_ROTATION','POS_INTERP','RESIDUAL','MERGE','LAYOUT','HEAD_SCATTER','Q_GATHER','QKV_BIAS','INJECT_NAN') | ForEach-Object {[Environment]::SetEnvironmentVariable("BLOOD_M263_$_",$null,'Process')}
[Environment]::SetEnvironmentVariable('BLOOD_M244_GRAPH',$null,'Process')
function ck {if($LASTEXITCODE){throw "command failed $LASTEXITCODE"}}
Copy-Item -LiteralPath $RoutingDll -Destination "$Output/m294_m150.dll"
Copy-Item -LiteralPath $RoutingLib -Destination "$Output/m294_m150.lib"
& $Clangxx -std=c++20 -O1 -shared -D_CRT_SECURE_NO_WARNINGS "-I$root/include" "-I$root/src" "-I$root/src/vision" "$PSScriptRoot/src/m263_pipeline.cpp" "$PSScriptRoot/m328_pipeline_owner_fixture.cpp" "$Output/m294_m150.lib" -o "$Output/m161_pipeline.dll";ck
& $Clang -O1 -c "$root/blood-engine/app/src/m161_pipeline.c" -o "$Output/m161_app_shim.obj";ck
& $Clangxx -std=c++20 -O1 "$PSScriptRoot/m328_pipeline_lifecycle_test.cpp" "$Output/m161_app_shim.obj" "$Output/m161_pipeline.lib" "$Output/m294_m150.lib" -o "$Output/owner-test.exe";ck
# Fresh isolated executable directory has no optional sidecar. Then create a
# fixture DLL that loads but lacks the required m202_ln export; the same
# actual failure path must release its routing owner on both scenarios.
& "$Output/owner-test.exe";ck
'__declspec(dllexport) int wrong_export(void){return 0;}'|Set-Content -LiteralPath "$Output/wrong.c" -Encoding ascii
& $Clang -shared "$Output/wrong.c" -o "$Output/m202_ln.dll";ck
& "$Output/owner-test.exe";ck
# A separately linked executable has no static import of the pipeline DLL,
# permitting an actual missing/wrong/successful dynamic-load sequence.
$shimDir=Join-Path $Output 'shim-first-use'
New-Item -ItemType Directory $shimDir|Out-Null
Copy-Item -LiteralPath "$Output/m294_m150.dll" -Destination $shimDir
& $Clangxx -std=c++20 -O1 "$PSScriptRoot/m328_shim_first_use_test.cpp" "$Output/m161_app_shim.obj" -o "$shimDir/shim-first-use.exe" ;ck
& "$shimDir/shim-first-use.exe" "$Output/m202_ln.dll" "$Output/m161_pipeline.dll";ck
# Real first symbol, wrong second symbol: partial initialization must never
# publish callbacks or retain either DLL, and a later valid retry can freeze.
Move-Item -LiteralPath "$Output/m202_ln.dll" -Destination "$Output/m202_gelu.dll"
'__declspec(dllexport) int m202_ln(const float*x,const float*w,const float*b,float*y,int r,int n,float e){return 0;}'|Set-Content -LiteralPath "$Output/ln.c" -Encoding ascii
& $Clang -shared "$Output/ln.c" -o "$Output/m202_ln.dll";ck
& "$Output/owner-test.exe" hooks;ck
& $Python -B -c "import runpy,sys; x=runpy.run_path(sys.argv[1]); n='m328_lifecycle_test.exe'; assert n in x['MEDIA'] and n not in x['RUNTIME']; print('M328 assembler build-only allowlist PASS')" "$root/blood-engine/assemble-portable-preview.py";ck
