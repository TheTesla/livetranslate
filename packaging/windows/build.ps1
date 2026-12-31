# MSI bauen (unter Windows):  powershell -File packaging\windows\build.ps1 [-Out dist]
# Braucht das .NET SDK ab Version 6. Alles Heruntergeladene ist auf eine Prüfsumme oder Version festgelegt.
param([string]$Out = "dist")
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false
function Run { $exe, $rest = $args; & $exe @rest; if ($LASTEXITCODE) { throw "$exe endete mit $LASTEXITCODE" } }

$here = $PSScriptRoot
$repo = (Resolve-Path "$here\..\..").Path
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$work = Join-Path ([IO.Path]::GetTempPath()) ("lt-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
$app = "$work\app"
New-Item -ItemType Directory -Force $app | Out-Null

Write-Host "== Python"
$url = "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
$sum = "51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da"
Invoke-WebRequest $url -OutFile "$work\python.tar.gz" -UseBasicParsing
if ((Get-FileHash "$work\python.tar.gz" -Algorithm SHA256).Hash -ne $sum) { throw "Prüfsumme von Python stimmt nicht" }
Run "$env:SystemRoot\System32\tar.exe" -xzf "$work\python.tar.gz" -C $app
$python = "$app\python\python.exe"

Write-Host "== LiveTranslate"
# Nur, was in Git steht: keine Reste aus dem Arbeitsordner
Run git -C $repo archive --format=tar -o "$work\src.tar" HEAD livetranslate pyproject.toml README.md LICENSE THIRD_PARTY.md
New-Item -ItemType Directory "$work\src" | Out-Null
Run "$env:SystemRoot\System32\tar.exe" -xf "$work\src.tar" -C "$work\src"
Run $python -m pip install -q --no-warn-script-location --disable-pip-version-check -c "$repo\packaging\constraints.txt" "$work\src[translate,speech,gui,audience]"
$version = (& $python -I -c "import livetranslate; print(livetranslate.__version__)").Trim()
Copy-Item "$repo\LICENSE", "$repo\THIRD_PARTY.md", "$here\livetranslate.cmd", "$here\livetranslate.ico" $app
foreach ($d in "Lib\test", "Lib\idlelib", "Lib\ensurepip", "Lib\tkinter", "tcl", "Scripts", "include", "libs") {
    Remove-Item -Recurse -Force "$app\python\$d" -ErrorAction SilentlyContinue
}
Get-ChildItem -Recurse -Directory -Filter __pycache__ "$app\python" | Remove-Item -Recurse -Force
Run $python -I -m compileall -q "$app\python\Lib"

Write-Host "== MSI"
# WiX 5: ab Version 6 verlangt der Hersteller von manchen Nutzern eine Gebühr
Run dotnet tool install wix --version 5.0.2 --tool-path "$work\wix"
$msi = "$Out\LiveTranslate-$version-x86_64.msi"
Run "$work\wix\wix.exe" build "$here\livetranslate.wxs" -arch x64 -d "Version=$version" -d "App=$app" -o $msi
Remove-Item -Force "$Out\*.wixpdb" -ErrorAction SilentlyContinue
$name = Split-Path $msi -Leaf
"$((Get-FileHash $msi -Algorithm SHA256).Hash.ToLower())  $name" | Out-File -Encoding ascii "$msi.sha256"
Remove-Item -Recurse -Force $work
Get-Item $msi | Format-List Name, Length
