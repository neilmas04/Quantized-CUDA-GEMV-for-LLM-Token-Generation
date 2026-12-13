$ErrorActionPreference = 'Stop'
$build = "$PSScriptRoot/../build"
# A missing checkpoint or Python environment must not silently shrink final coverage.
$inventory = ctest --test-dir $build -C Release --show-only=json-v1
if ($LASTEXITCODE) { throw 'Cannot read CTest inventory' }
$registered = ($inventory -join "`n" | ConvertFrom-Json).tests.name
foreach ($name in 'device-info','vector-add','openmp','cpu-test','omp-test','basic-test',
         'optimized-test','quantization-test','int8-test','profile','native-binding',
         'quantized-linear','llm-baseline','llm-int8') {
    if ($registered -notcontains $name) { throw "Missing $name. Check the local environment and model, then rebuild." }
}
ctest --test-dir $build -C Release --output-on-failure --no-tests=error
if ($LASTEXITCODE) { throw 'CTest failed' }
