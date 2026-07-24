$ErrorActionPreference = "Stop"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$python = [IO.Path]::GetFullPath(
    (Join-Path $PSScriptRoot "..\..\.venv\Scripts\python.exe")
)
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project virtual environment not found: $python"
}

& $python -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

function Decode-Utf8([string]$Value) {
    [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($Value))
}

$emergenceQuestion = Decode-Utf8 "5LuA5LmI5piv5raM546w6IO95Yqb77yf"
$examQuestion = Decode-Utf8 "6ICD6K+V6aKY5Z6L5pyJ5ZOq5Lqb77yf"
$unknownQuestion = Decode-Utf8 "6aOf5aCC5Yeg54K55YWz6Zeo77yf"

& $python -m app.cli --rebuild --question $emergenceQuestion
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python -m app.cli --question $examQuestion
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python -m app.cli --question $unknownQuestion
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
