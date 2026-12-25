# Launch the compact Skydive-style floating top bar for local-skydive.
# Pass `--console` to attach a console window for verbose diagnostics.
$ErrorActionPreference = "Stop"
$ScriptDir = $PSScriptRoot
$BarPy = Join-Path $ScriptDir "skydive_bar.py"
$UseConsole = $args -contains "--console"

$PythonwExe = Join-Path $ScriptDir ".venv\Scripts\pythonw.exe"
$PythonExe = Join-Path $ScriptDir ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe."
    exit 1
}

if ($UseConsole -or -not (Test-Path $PythonwExe)) {
    $Forward = @($args | Where-Object { $_ -ne "--console" })
    & $PythonExe $BarPy @Forward
    exit $LASTEXITCODE
}

Start-Process -FilePath $PythonwExe -ArgumentList "`"$BarPy`"" -WorkingDirectory $ScriptDir
Write-Host "Launched local-skydive floating top bar."
