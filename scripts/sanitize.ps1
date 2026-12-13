param([ValidateSet('memcheck','initcheck','synccheck','racecheck')]
      [string[]]$Tools = @('memcheck','initcheck','synccheck','racecheck'),
      [ValidateSet('basic-test','optimized-test','int8-test','vector-add')]
      [string[]]$Cases = @('basic-test','optimized-test','int8-test','vector-add'))
$ErrorActionPreference='Stop'
$root = Split-Path $PSScriptRoot
$id = Get-Date -Format yyyyMMdd_HHmmss_fff
$folder = "$root/evidence/logs/sanitizer_$id"
New-Item -ItemType Directory $folder | Out-Null
$source = "$root/build/release/qgemv.exe"
$hash = (Get-FileHash $source).Hash
$copies = "$root/build/sanitizer_$id"
New-Item -ItemType Directory $copies | Out-Null
Write-Output "Compute Sanitizer logs: $folder"
$failures = @()
foreach ($tool in $Tools) {
    $targets = @('optimized-test','int8-test')
    if ($tool -eq 'memcheck' -or $tool -eq 'initcheck') { $targets += @('vector-add','basic-test') }
    foreach ($case in $targets) {
        if ($Cases -notcontains $case) { continue }
        $exe = "$copies/$tool-$case.exe"
        Copy-Item $source -Destination $exe
        if ((Get-FileHash $exe).Hash -ne $hash) { throw "Test copy changed" }
        $options = @('--target-processes','application-only','--launch-timeout','20','--tool',$tool,'--error-exitcode','42')
        if ($tool -eq 'memcheck') { $options += @('--leak-check','full') }
        $file = "$folder/$tool-$case.txt"
        $ErrorActionPreference = 'Continue'
        & compute-sanitizer @options $exe "--$case" 2>&1 | ForEach-Object { $_.ToString() } | Set-Content $file
        $code = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        $report = Get-Content $file -Raw
        $summary = if ($tool -eq 'racecheck') {'0 hazards displayed \(0 errors, 0 warnings\)'} else {'ERROR SUMMARY: 0 errors'}
        $valid = $code -eq 0 -and $report -match $summary -and $report -match 'PASS'
        if ($tool -eq 'memcheck') { $valid = $valid -and $report -match 'LEAK SUMMARY: 0 bytes leaked' }
        if (!$valid) { $failures += "$tool $case"; Write-Output "INCOMPLETE $tool $case exit $code" }
        else { Write-Output "PASS $tool $case" }
    }
}
if ($failures.Count) { throw "Inspect $folder for: $failures" }
