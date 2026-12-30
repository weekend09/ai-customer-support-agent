# Local launcher for Windows: creates the venv if needed, installs/updates
# dependencies, then serves the app on http://localhost:8501.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    py -3.12 -m venv .venv
}
& $venvPython -m pip install -q -r requirements.txt
& $venvPython -m streamlit run streamlit_app.py
