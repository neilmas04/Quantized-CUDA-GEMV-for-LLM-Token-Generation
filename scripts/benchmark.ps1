$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$exe = "$root/build/release/qgemv.exe"
$now = Get-Date
$id = $now.ToString('yyyyMMdd_HHmmss_fff')
$raw = "$root/results/raw/$id"
New-Item -ItemType Directory -Path $raw | Out-Null
$gpu = nvidia-smi --query-gpu=name --format=csv,noheader -i 0
if ($LASTEXITCODE) { throw 'GPU query failed' }
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
$meta = [ordered]@{
    run_id=$id; timestamp=$now.ToString('o'); cpu=$cpu; gpu=$gpu
    team=[Math]::Min(16,[Environment]::ProcessorCount); seed=304
    build='Release'; architecture='sm_89'; executable_sha256=(Get-FileHash $exe).Hash
}
$meta | ConvertTo-Json | Set-Content "$raw/metadata.json" -Encoding UTF8
& $exe --device-info | Tee-Object "$raw/device.txt"
if ($LASTEXITCODE) { throw 'Device check failed' }
& $exe --benchmark "$raw/samples.csv" $meta.team 2>&1 | Tee-Object "$raw/execution.txt"
if ($LASTEXITCODE) { throw "Benchmark failed. See $raw" }
py -3.11 "$root/python/summarize.py" $id 2>&1 | Tee-Object "$raw/summary_log.txt"
if ($LASTEXITCODE) { throw "Summary failed. See $raw" }
Write-Output "Validated results: $root/results/processed/$id"
