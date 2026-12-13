$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$id = Get-Date -Format yyyyMMdd_HHmmss_fff
$out = "$root/results/profiling/$id"
New-Item -ItemType Directory -Path $out | Out-Null
$exe = "$root/build/release/qgemv.exe"
Write-Output "Profile $out"
function Invoke-ProfileTool([string]$name, [string]$program, [string[]]$arguments) {
    if (!$program) {
        "$name unavailable" | Set-Content "$out/$name.txt"
        return -1
    }
    $ErrorActionPreference = 'Continue'
    "$program $arguments" | Add-Content "$out/commands.txt"
    & $program @arguments 2>&1 | ForEach-Object { $_.ToString() } | Set-Content "$out/$name.txt" -Encoding UTF8
    $code = $LASTEXITCODE
    "$name exit $code" | Add-Content "$out/commands.txt"
    return $code
}
$ncu = (Get-Command ncu -ErrorAction SilentlyContinue).Source
$nsys = (Get-Command nsys -ErrorAction SilentlyContinue).Source
if (!$nsys) {
    $nsys = Get-ChildItem "$env:ProgramFiles/NVIDIA Corporation/Nsight Systems */target-windows-x64/nsys.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
}
$san = (Get-Command compute-sanitizer -ErrorAction SilentlyContinue).Source
$dump = (Get-Command cuobjdump -ErrorAction SilentlyContinue).Source
foreach ($tool in @($ncu,$nsys,$san)) {
    if ($tool) { "$tool" | Add-Content "$out/versions.txt"; & $tool --version | Add-Content "$out/versions.txt" }
}
if (!$san) { 'Compute Sanitizer unavailable' | Add-Content "$out/versions.txt" }
Get-FileHash $exe | Format-List | Out-File "$out/binary.txt"
if ((Invoke-ProfileTool verify $exe @('--profile')) -ne 0) { throw "Verification failed in $out" }
Get-Content "$out/verify.txt"
$resources = Invoke-ProfileTool resources $dump @('--dump-resource-usage',$exe)
$compute = Invoke-ProfileTool compute $ncu @('--launch-skip','60','--launch-count','3','--section','SpeedOfLight','--section','LaunchStats','--section','Occupancy','--section','MemoryWorkloadAnalysis','--export',"$out/counters",'--page','details',$exe,'--profile')
Write-Output "Nsight Compute exit $compute"
Get-Content "$out/compute.txt" | Select-Object -First 10
$systems = Invoke-ProfileTool systems $nsys @('profile','--trace=cuda','--show-output=true','--sample=none','--cpuctxsw=none','--output',"$out/trace",$exe,'--profile')
Write-Output "Nsight Systems exit $systems"
Get-Content "$out/systems.txt" | Select-Object -Last 10
if (Test-Path "$out/trace.nsys-rep") {
    $stats = Invoke-ProfileTool stats $nsys @('stats','--report','cuda_gpu_kern_gb_sum:base,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum','--format','csv',"$out/trace.nsys-rep")
    Get-Content "$out/stats.txt" | Select-Object -First 18
}
Get-Content "$out/commands.txt"

if ($systems -eq 0 -and $stats -eq 0 -and (Test-Path "$out/trace.sqlite")) {
    py -3.11 "$root/python/profile_summary.py" $out
    if ($LASTEXITCODE) {throw "Trace validation failed. See $out"}
} elseif ($compute -ne 0) {
    throw "No verified profile. See $out"
}

