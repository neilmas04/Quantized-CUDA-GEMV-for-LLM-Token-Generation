param([switch]$Fresh)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue) -or $env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
$configure = @('-S',$root,'-B',"$root/build",'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
               '-DCMAKE_CUDA_ARCHITECTURES=89-real',"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY:PATH=$root/build/release")
$compile = @('--build',"$root/build",'--config','Release')
if ($Fresh) {
    $configure += '--fresh'
    $compile += '--clean-first'
}
cmake @configure
if ($LASTEXITCODE) { throw 'Configuration failed' }
cmake @compile
if ($LASTEXITCODE) { throw 'Build failed' }
foreach ($file in 'qgemv.exe','qgemv_native.dll') {
    (Resolve-Path "$root/build/release/$file").Path
}
