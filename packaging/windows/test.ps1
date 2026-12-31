# Fertige MSI prüfen: installieren, starten, benutzen, entfernen.   powershell -File packaging\windows\test.ps1 DATEI
param([Parameter(Mandatory)][string]$Msi)
$ErrorActionPreference = "Stop"
$Msi = (Resolve-Path $Msi).Path
$dir = "$env:LOCALAPPDATA\Programs\LiveTranslate"
$link = "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\LiveTranslate.lnk"
$tmp = New-Item -ItemType Directory -Force (Join-Path ([IO.Path]::GetTempPath()) "lt-test")
$env:LIVETRANSLATE_CONFIG = "$tmp\config"; $env:LIVETRANSLATE_MODELS = "$tmp\models"; $env:LIVETRANSLATE_DATA = "$tmp\data"
function Setup($what) {
    $p = Start-Process msiexec -ArgumentList $what, "`"$Msi`"", "/qn", "/l*v", "`"$tmp\msi.log`"" -Wait -PassThru
    if ($p.ExitCode) { Get-Content "$tmp\msi.log" -Tail 60; throw "msiexec $what endete mit $($p.ExitCode)" }
}
function Check($ok, $what) { if (-not $ok) { throw "Fehlt: $what" }; Write-Host "ok  $what" }
function Wait-Page($port) {
    foreach ($i in 1..60) {
        try { return Invoke-RestMethod "http://127.0.0.1:$port/api/state" -TimeoutSec 2 } catch { Start-Sleep 1 }
    }
    Get-Content "$tmp\config\protokoll.txt" -ErrorAction SilentlyContinue
    throw "Bedienseite auf Port $port antwortet nicht"
}
function Quit($port) { Invoke-RestMethod -Method Post "http://127.0.0.1:$port/api/quit" -Headers @{Origin = "http://127.0.0.1:$port"} | Out-Null }

Setup "/i"
Check (Test-Path $link) "Eintrag im Startmenü"
Check ([Environment]::GetEnvironmentVariable("PATH", "User") -like "*LiveTranslate*") "Eintrag in PATH"
$cmd = "$dir\livetranslate.cmd"
Check ((& $cmd --version) -match "^livetranslate \d") "livetranslate --version"
& $cmd devices | Out-Null
Check ($LASTEXITCODE -eq 0) "Audiogeräte lesbar"
& "$dir\python\python.exe" -I -c "import transcribe_cpp, faster_whisper, ctranslate2, sentencepiece, piper_tts, webview, segno, py3langid"
Check ($LASTEXITCODE -eq 0) "alle Pakete ladbar"

$web = Start-Process $cmd -ArgumentList "web --port 18765 --no-browser --audience --audience-port 18766 --songs" -PassThru -WindowStyle Hidden
Check ((Wait-Page 18765).state -eq "stopped") "Bedienseite"
Check ((Invoke-WebRequest "http://127.0.0.1:18765/plugins/songs/" -UseBasicParsing).StatusCode -eq 200) "Songs"
Check ((Invoke-WebRequest "http://127.0.0.1:18766/text" -UseBasicParsing).StatusCode -eq 200) "Zuhörerseite"
Quit 18765
Check ($web.WaitForExit(30000)) "Programm endet"

# So startet es das Startmenü: ohne Konsole
$gui = Start-Process "$dir\python\pythonw.exe" -ArgumentList "-I -m livetranslate gui --port 18767" -PassThru
Check ((Wait-Page 18767).state -eq "stopped") "Start ohne Konsole"
$window = $false
foreach ($i in 1..20) { $gui.Refresh(); if ($gui.MainWindowTitle -eq "LiveTranslate") { $window = $true; break }; Start-Sleep 1 }
Get-Content "$tmp\config\protokoll.txt"
Check $window "eigenes Fenster"
Stop-Process -Id $gui.Id -Force
$gui.WaitForExit()
Start-Sleep 3

Setup "/x"
Check (-not (Test-Path $link)) "Startmenü aufgeräumt"
Check (-not (Test-Path "$dir\python\python.exe")) "Programmordner aufgeräumt"
Check ([Environment]::GetEnvironmentVariable("PATH", "User") -notlike "*LiveTranslate*") "PATH aufgeräumt"
Write-Host "MSI in Ordnung"
