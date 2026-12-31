# LiveTranslate

[English version](README.en.md)

Schreibt gesprochene Sprache live mit, übersetzt sie und liest die Übersetzung vor. Alles rechnet auf dem eigenen
Rechner, es gehen keine Aufnahmen und keine Texte ins Internet.

![Bedienseite: links die Einstellungen, rechts Deutsch, Englisch und Spanisch nebeneinander](docs/bild-bedienung.png)

- **Mitschreiben** mit rund 3 % Wortfehlern auf vorgelesenem Deutsch, live genauso gut wie bei einer fertigen Datei
- **Übersetzen** aus Deutsch nach Englisch, Spanisch, Französisch, Italienisch; dazu Englisch, Spanisch und Französisch
  als gesprochene Sprache mit weniger Zielen
- **Vorlesen**, auch zwei Sprachen gleichzeitig: auf dem linken und rechten Kanal oder auf zwei Geräten
- **Glossar** für Namen und Fachwörter: korrigiert falsch Gehörtes und legt Übersetzungen fest
- **Zuhörerseite** (Plugin): Zuhörer lesen und hören im WLAN am eigenen Handy mit
- **Songs** (Plugin): Liedtexte für den Beamer, die dem Gesang folgen, auch mit Strophen in wechselnden Sprachen
- Bedienung im Browser, im eigenen Fenster oder auf der Kommandozeile

## Ausprobieren

**Linux, ohne Installation:** Die Datei `LiveTranslate-…-x86_64.AppImage` von der
[Release-Seite](https://github.com/TheTesla/livetranslate/releases/latest) laden, in den Dateieigenschaften „Als Programm
ausführen“ einschalten und doppelklicken. Die Bedienseite öffnet sich im Browser.

**Mit pip** (Python 3.10 oder neuer):

```bash
sudo apt install git python3-venv libportaudio2      # Debian und Ubuntu
python3 -m venv livetranslate
source livetranslate/bin/activate                    # in jedem neuen Terminal wiederholen
pip install "livetranslate[all] @ git+https://github.com/TheTesla/livetranslate"
livetranslate web
```

Beim ersten Start lädt das Programm die Modelle: 2,4 GB für die Erkennung und je Sprache rund 150 MB für die Übersetzung und
60 MB für die Stimme. Danach geht alles ohne Internet.

## Voraussetzungen

| | |
|---|---|
| Grafikkarte | mit Vulkan und 4 GB Speicher; entwickelt auf einer NVIDIA T550 (Laptop) |
| ohne Grafikkarte | geht, aber die Erkennung kommt auf vielen Rechnern live nicht nach |
| Betriebssystem | entwickelt und getestet unter Linux; Windows und macOS sind ungetestet |

## Benutzen

```bash
livetranslate web                                   # Bedienseite im Browser
livetranslate gui                                   # dieselbe Seite im eigenen Fenster
livetranslate --rolling                             # Mikrofon mitschreiben, im Terminal
livetranslate --rolling --speak en,es               # dazu Englisch links, Spanisch rechts vorlesen
livetranslate --rolling --speak en=5,es=7           # je Sprache ein Ausgabegerät
livetranslate devices                               # Nummern der Geräte
livetranslate file vortrag.wav --srt vortrag.srt --translate en     # Datei, so schnell wie möglich
livetranslate --help
```

Mit dem AppImage geht dasselbe, statt `livetranslate` steht dann der Name der Datei: `./LiveTranslate-…AppImage devices`.

Bedienseite und Fenster sichern jede Mitschrift Satz für Satz unter `~/.local/share/livetranslate/mitschriften`. Dort bleibt sie,
bis man sie löscht.

Beim Vorlesen Kopfhörer benutzen, sonst hört das Mikrofon die Übersetzung mit.

**Welches Verfahren?**

| | Text steht fest nach | Wortfehler (FLEURS `dev`) |
|---|---|---|
| Schnell endgültig (`--rolling`) | etwa 4 s | 3,5 % |
| Am genauesten (Standard im Terminal) | etwa 20 s | 3,1 % |

**Glossar:** auf der Bedienseite oder als CSV-Datei mit `--glossary`, Beispiel: [examples/glossar.csv](examples/glossar.csv).

**Songs:** Auf der Bedienseite einschalten, Texte laden ([Beispiel](examples/lied.txt)) und „Anzeige für Beamer“ öffnen. Mit
Pfeiltasten lässt sich jederzeit von Hand weiterschalten. Im Test mit einzelnen Sängerinnen und Sängern ohne Band war 85 bis
99 % der Zeit die richtige Zeile zu sehen. Mit einer singenden Gemeinde ist es noch nicht gemessen.

## Grenzen

- Die Übersetzung arbeitet Satz für Satz. Lange, verschachtelte freie Rede wird holprig und manchmal falsch übersetzt.
- `--translator hy-mt3` übersetzt freie Rede besser, braucht aber [Ollama](https://ollama.com) und eine schnellere
  Grafikkarte mit mehr als 4 GB.
- Vor festgelegten Glossar-Übersetzungen kann der Artikel falsch sein („an heat pump“), denn der Übersetzer sieht nur einen Platzhalter.
- Eigennamen sind die häufigste Fehlerquelle der Erkennung. Dafür ist das Glossar da.

Messwerte und Verfahren: [docs/STREAMING.md](docs/STREAMING.md), Modellvergleich: [docs/MODELLE.md](docs/MODELLE.md).

## Sicherheit

Die Bedienseite ist nur auf dem eigenen Rechner erreichbar. Die Zuhörerseite ist aus, bis man sie einschaltet; dann kann jeder
im selben Netz mitlesen, aber nichts bedienen. Die Verbindung ist unverschlüsselt. Mehr: [SECURITY.md](SECURITY.md).

## Mitmachen und Lizenz

[CONTRIBUTING.md](CONTRIBUTING.md) erklärt den Einstieg, [docs/PLUGINS.md](docs/PLUGINS.md) eigene Plugins.

LiveTranslate ist freie Software unter der [AGPL-3.0](LICENSE) oder neuer, auch für kommerzielle Nutzung. Wer eine geänderte
Fassung weitergibt oder über das Netz anbietet, muss deren Quelltext anbieten. Modelle und Stimmen haben eigene Lizenzen, siehe
[THIRD_PARTY.md](THIRD_PARTY.md); alle voreingestellten erlauben kommerzielle Nutzung.
