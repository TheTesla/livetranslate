# LiveTranslate

[English version](https://github.com/TheTesla/livetranslate/blob/main/README.en.md)

Schreibt gesprochene Sprache live mit, übersetzt sie und liest die Übersetzung vor. Alles rechnet auf dem eigenen
Rechner, es gehen keine Aufnahmen und keine Texte ins Internet.

![Bedienseite: links die Einstellungen, rechts Deutsch, Englisch und Spanisch nebeneinander](https://raw.githubusercontent.com/TheTesla/livetranslate/main/docs/bild-bedienung.png)

- **Mitschreiben** mit rund 3 % Wortfehlern auf vorgelesenem Deutsch, live genauso gut wie bei einer fertigen Datei
- **Übersetzen** zwischen Deutsch, Englisch, Spanisch und Französisch, dazu nach Italienisch. Die gesprochene Sprache kann
  von Satz zu Satz wechseln („Automatisch erkennen“)
- **Vorlesen**, auch zwei Sprachen gleichzeitig: auf dem linken und rechten Kanal oder auf zwei Geräten
- **Glossar** für Namen und Fachwörter: korrigiert falsch Gehörtes und legt Übersetzungen fest
- **Zuhörerseite** (Plugin): Zuhörer lesen und hören im WLAN am eigenen Handy mit
- **Songs** (Plugin): Liedtexte für den Beamer, die dem Gesang folgen, auch mit Strophen in wechselnden Sprachen
- **Projekte**: Ton, Text mit Zeitstempeln, Übersetzungen und vorgelesener Ton einer Aufnahme in einem Ordner
- **Profile** merken sich alle Einstellungen unter einem Namen
- Bedienung im Browser, im eigenen Fenster oder auf der Kommandozeile

## Ausprobieren

**Linux, ohne Installation:** Die Datei `LiveTranslate-…-x86_64.AppImage` von der
[Release-Seite](https://github.com/TheTesla/livetranslate/releases/latest) laden, in den Dateieigenschaften „Als Programm
ausführen“ einschalten und doppelklicken. Die Bedienseite öffnet sich im Browser.

**Windows:** `LiveTranslate-…-x86_64.msi` von derselben Seite laden und doppelklicken. Danach steht LiveTranslate im Startmenü und
öffnet sich im eigenen Fenster; Administratorrechte sind nicht nötig. Die Datei ist nicht signiert, Windows warnt deshalb beim ersten
Mal: „Weitere Informationen“, dann „Trotzdem ausführen“.

**Mit pip** (Python 3.10 oder neuer):

```bash
sudo apt install python3-venv libportaudio2      # Debian und Ubuntu
python3 -m venv livetranslate
source livetranslate/bin/activate                    # in jedem neuen Terminal wiederholen
pip install "livetranslate[all]"
livetranslate web
```

Beim ersten Start lädt das Programm die Modelle: 2,4 GB für die Erkennung und je Sprache rund 150 MB für die Übersetzung und
60 MB für die Stimme. „Automatisch erkennen“ braucht je Zielsprache drei oder vier Übersetzungsmodelle, zusammen 500 bis 650 MB. Danach geht alles ohne Internet.

## Voraussetzungen

| | |
|---|---|
| Grafikkarte | mit Vulkan und 4 GB Speicher; entwickelt auf einer NVIDIA T550 (Laptop) |
| ohne Grafikkarte | geht, aber die Erkennung kommt auf vielen Rechnern live nicht nach |
| Betriebssystem | entwickelt unter Linux; unter Windows sind nur Installation und Start automatisch getestet, macOS gar nicht |

## Benutzen

```bash
livetranslate web                                   # Bedienseite im Browser
livetranslate gui                                   # dieselbe Seite im eigenen Fenster
livetranslate --rolling                             # Mikrofon mitschreiben, im Terminal
livetranslate --rolling --speak en,es               # dazu Englisch links, Spanisch rechts vorlesen
livetranslate --rolling --speak en=5,es=7           # je Sprache ein Ausgabegerät
livetranslate --rolling --language auto --translate de,en    # Deutsch und Englisch gemischt
livetranslate --rolling --project Vortrag           # alles in ~/LiveTranslate/Vortrag/ speichern
livetranslate --profile Gottesdienst                # auf der Bedienseite gespeicherte Einstellungen
livetranslate devices                               # Nummern der Geräte
livetranslate file vortrag.wav --srt vortrag.srt --translate en     # Datei, so schnell wie möglich
livetranslate --help
```

Mit dem AppImage geht dasselbe, statt `livetranslate` steht dann der Name der Datei: `./LiveTranslate-…AppImage devices`.

**Projekt:** Name auf der Bedienseite eintragen oder `--project`. Jede Aufnahme bekommt darin einen Ordner mit Datum und Uhrzeit:

| Datei | Inhalt | abschaltbar als |
|---|---|---|
| `original.flac` | Ton, wie ihn die Erkennung hört (16 kHz, mono) | `audio` |
| `original.txt`, `original.srt` | Text und Untertitel mit Zeitstempeln | `text` |
| `en.txt`, `en.srt`, … | dasselbe je Übersetzung | `translations` |
| `en.flac`, … | vorgelesener Ton, zeitlich passend zum Original; nur für Sprachen mit „vorlesen“ | `speech` |

Ohne Projekt sichern Bedienseite und Fenster nur den Text, Satz für Satz unter `~/.local/share/livetranslate/mitschriften`. Alles
bleibt, bis man es löscht.

**Automatisch erkennen** unterscheidet Deutsch, Englisch, Spanisch und Französisch je Satz. Sehr kurze Sätze („OK.“) zählen zur
Sprache davor. Was schon in einer Zielsprache gesprochen wird, erscheint dort unverändert und wird nicht vorgelesen.
Wird nur eine Sprache gesprochen, stellt man sie besser fest ein: Sonst wird aus einem „ähm“ gelegentlich „um yeah“.

Beim Vorlesen Kopfhörer benutzen, sonst hört das Mikrofon die Übersetzung mit.

**Welches Verfahren?**

| | Text steht fest nach | Wortfehler (FLEURS `dev`) |
|---|---|---|
| Schnell endgültig (`--rolling`) | etwa 4 s | 3,5 % |
| Am genauesten (Standard im Terminal) | etwa 20 s | 3,1 % |

**Glossar:** auf der Bedienseite oder als CSV-Datei mit `--glossary`, Beispiel: [examples/glossar.csv](https://github.com/TheTesla/livetranslate/blob/main/examples/glossar.csv).

**Songs:** Auf der Bedienseite einschalten, Texte laden ([Beispiel](https://github.com/TheTesla/livetranslate/blob/main/examples/lied.txt)) und „Anzeige für Beamer“ öffnen. Mit
Pfeiltasten lässt sich jederzeit von Hand weiterschalten. Im Test mit einzelnen Sängerinnen und Sängern ohne Band war 85 bis
99 % der Zeit die richtige Zeile zu sehen. Mit einer singenden Gemeinde ist es noch nicht gemessen.

## Grenzen

- Die Übersetzung arbeitet Satz für Satz. Lange, verschachtelte freie Rede wird holprig und manchmal falsch übersetzt.
- `--translator hy-mt3` übersetzt freie Rede besser, braucht aber [Ollama](https://ollama.com) und eine schnellere
  Grafikkarte mit mehr als 4 GB.
- Vor festgelegten Glossar-Übersetzungen kann der Artikel falsch sein („an heat pump“), denn der Übersetzer sieht nur einen Platzhalter.
- Eigennamen sind die häufigste Fehlerquelle der Erkennung. Dafür ist das Glossar da.

Messwerte und Verfahren: [docs/STREAMING.md](https://github.com/TheTesla/livetranslate/blob/main/docs/STREAMING.md), Modellvergleich: [docs/MODELLE.md](https://github.com/TheTesla/livetranslate/blob/main/docs/MODELLE.md).

## Sicherheit

Die Bedienseite ist nur auf dem eigenen Rechner erreichbar. Die Zuhörerseite ist aus, bis man sie einschaltet; dann kann jeder
im selben Netz mitlesen, aber nichts bedienen. Die Verbindung ist unverschlüsselt. Mehr: [SECURITY.md](https://github.com/TheTesla/livetranslate/blob/main/SECURITY.md).

## Mitmachen und Lizenz

[CONTRIBUTING.md](https://github.com/TheTesla/livetranslate/blob/main/CONTRIBUTING.md) erklärt den Einstieg, [docs/PLUGINS.md](https://github.com/TheTesla/livetranslate/blob/main/docs/PLUGINS.md) eigene Plugins.

LiveTranslate ist freie Software unter der [AGPL-3.0](https://github.com/TheTesla/livetranslate/blob/main/LICENSE) oder neuer, auch für kommerzielle Nutzung. Wer eine geänderte
Fassung weitergibt oder über das Netz anbietet, muss deren Quelltext anbieten. Modelle und Stimmen haben eigene Lizenzen, siehe
[THIRD_PARTY.md](https://github.com/TheTesla/livetranslate/blob/main/THIRD_PARTY.md); alle voreingestellten erlauben kommerzielle Nutzung.
