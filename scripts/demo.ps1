param([switch]$Fast)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$options = @()
if ($Fast) { $options += '--fast' }
& "$root/.venv/Scripts/python.exe" -u "$root/python/demo.py" @options
if ($LASTEXITCODE) { throw "QGEMV demonstration failed ($LASTEXITCODE)" }
