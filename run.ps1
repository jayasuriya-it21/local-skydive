# Do NOT add a `param(...)` block — keeping this a simple script prevents
# PowerShell from intercepting flags like `--info` as common parameters
# (`-InformationAction` / `-InformationVariable`).
$ErrorActionPreference = "Stop"
$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$MainPy = Join-Path $PSScriptRoot "main.py"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Create it with: uv venv --python 3.11 .venv && uv pip install --python .venv\Scripts\python.exe -r requirements.txt"
    exit 1
}

& $VenvPython $MainPy @args
exit $LASTEXITCODE
