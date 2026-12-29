# Baut das Windows-Installationsprogramm: installer\windows\bauen.ps1 <Zielordner>
param([string]$Ziel)
$ErrorActionPreference = "Stop"; $PSNativeCommandUseErrorActionPreference = $true
Set-Location "$PSScriptRoot\..\.."
$version = (Select-String -Path karaoke_studio.py -Pattern '^VERSION = "(.*)"$' -Encoding utf8).Matches[0].Groups[1].Value
$quelle = Join-Path $env:RUNNER_TEMP "Programm"
New-Item -ItemType Directory -Force $quelle, $Ziel | Out-Null
$py = Join-Path $env:RUNNER_TEMP "py"
uv python install 3.11 --install-dir $py
Move-Item (Get-ChildItem $py -Directory -Filter "cpython-3.11.*-windows-*" | Select-Object -First 1).FullName "$quelle\python"
uv pip install --python "$quelle\python\python.exe" --break-system-packages --link-mode copy -r karaoke_studio.py
Copy-Item karaoke_studio.py, symbol.png, installer\windows\symbol.ico $quelle
Copy-Item (Get-Command uv).Source "$quelle\uv.exe"
$iscc = @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { choco install innosetup -y --no-progress; $iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" }
& $iscc /Qp "/DVersion=$version" "/DQuelle=$quelle" "/O$Ziel" installer\windows\setup.iss
