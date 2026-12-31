# LiveTranslate als Open-Source-Projekt: Entwurf

## Wozu

Aus dem Versuchsprojekt wird ein installierbares Programm, mit dem eine Person einen deutschen Vortrag
live mitschreiben, übersetzen und vorlesen lassen kann: über Kommandozeile, WebUI oder Desktop-Fenster.
Alles rechnet lokal.

**Vorgabe des Auftraggebers:** WebUI und GUI sind hauptsächlich für die Person am Rechner. Eine Seite für
Zuhörer gibt es nur als Option/Plugin. Eine Glossarfunktion ist gewünscht. Übersetzungsmodelle müssen auch kommerziell nutzbar sein.

## Ziele

- Ein Programm, ein Name: `livetranslate` (Kommandozeile), `livetranslate file`, `livetranslate web`, `livetranslate gui`.
- `pip install .` genügt für die Erkennung; Zusätze: `[translate]`, `[speech]`, `[web]`, `[gui]`, `[all]`.
- Der fertige Text bleibt live und offline bitgleich (Cohere, ganzer Vortrag, `docs/STREAMING.md`).
- Lizenz AGPL-3.0-or-later, README deutsch und englisch, automatische Tests ohne GPU auf GitHub.
- Installation mit pip: direkt vom GitHub-Link und über PyPI (Name `livetranslate` war am 31.12.2026 frei).
- Der GitHub-Link genügt zum Weitergeben: Ein Release enthält ein AppImage, das GitHub Actions bei jedem Versions-Tag baut.

## Nicht-Ziele

Cloud-Dienst, Benutzerkonten, Betrieb im offenen Internet, Installer für Windows und macOS,
neue Erkennungsverfahren.

## Was ein Fehlschlag wäre

- Schlechterer oder anderer Text als vor dem Umbau.
- Eine Bedienseite, die andere im WLAN ohne Absicht erreichen oder steuern können.
- Erfundene Sätze, die vorgelesen werden (NLLB, gemessen am 31.12.2026).
- Drei Oberflächen, die auseinanderlaufen.

## Geprüfte Wege

| Weg | Abwägung |
|---|---|
| **Ein Kern, eine Weboberfläche, GUI = dieselbe im eigenen Fenster** (gewählt) | nur eine Oberfläche zu pflegen; GUI braucht pywebview |
| Eigene Qt-GUI plus WebUI | nativer, aber alles doppelt, große Abhängigkeit |
| Gradio/Streamlit | schnell gebaut, aber schlecht für laufenden Text, Zuhörerseite kaum trennbar |

## Aufbau

```
livetranslate/
  asr/        seek_stream, cohere_step, rolling, fast_preview, fuse   (nur verschoben)
  audio.py    Mikrofon, Datei in Echtzeit, Geräteliste, Datei laden
  translate/  Schnittstelle Translator, Opus-MT (Standard), weitere Modelle, Glossar
  speech.py   Satzschnitt, Stimmen, Ausgabegeräte (aus interpret.py)
  session.py  Einstellungen + Session: start(), stop(), Ereignisse
  glossary.py Glossar: Hörvarianten, Platzhalter, Laden und Speichern
  export.py   Text und SRT
  cli.py      Kommandozeile
  web/        Server + statische Seite (ohne Build-Schritt, ohne CDN)
  gui.py      Fenster um dieselbe Seite
  plugins/audience/   Zuhörerseite
tools/        Messwerkzeuge, dazu die alten Vergleichsverfahren; nicht im Paket
```

**Session** ist die einzige Stelle, die Erkennung, Übersetzung und Stimme verbindet. Sie meldet
Ereignisse: `state`, `preview`, `final`, `translation`, `audio`, `warning`, `error`. Kommandozeile,
Web, GUI und Plugins lesen nur diese Ereignisse. Es läuft höchstens eine Session gleichzeitig.
Die Zeit kommt weiter aus der Sample-Zahl.

## Bedienseite

```
┌ LiveTranslate ───────────────────────── ● läuft 00:12:41 ┐
│ Quelle [Mikrofon ▾]  Verfahren [Schnell endgültig ▾]     │
│ Übersetzen [x] Englisch  [x] Spanisch                    │
│ Vorlesen   [x] Englisch → [Kopfhörer ▾]  [ ] Spanisch    │
│ [ Stopp ]   [Glossar …]           [Text] [SRT] speichern │
├──────────────────────────────┬───────────────────────────┤
│ Deutsch                      │ Englisch | Spanisch       │
│ Das sind zwei Effekte …      │ These are two effects …   │
│ (grau: Vorschau)             │                           │
├──────────────────────────────┴───────────────────────────┤
│ ⚠ 2 Chunks verworfen: 6 s Audio fehlen                   │
└──────────────────────────────────────────────────────────┘
```

Das Mikrofon wird am Rechner aufgenommen, nicht im Browser. Neu geladene Seiten zeigen den bisherigen Text.

## Plugin für Zuhörer

- Aus, solange es nicht mit `livetranslate web --audience` oder dem Schalter auf der Bedienseite an ist.
- Eigener Server auf eigenem Port. Nur dieser ist im WLAN erreichbar, die Bedienseite bleibt auf `127.0.0.1`.
- Sprache wählen, mitlesen, Ton satzweise im Browser hören; QR-Code auf der Bedienseite. Keine Steuerung.
- Plugins melden sich über die Entry-Point-Gruppe `livetranslate.plugins` an, Fremde können also eigene schreiben.

## Plugin für Songs

Zeigt Liedtexte auf einer eigenen Seite (Beamer, zweiter Bildschirm) und folgt dem Gesang.

**Vorgabe des Auftraggebers:** Eingang ist eine einzelne Stimme oder die Gemeinde, am Mischpult einstellbar, ohne Band.
Songs sind deutsch, englisch, spanisch, auch mit Strophen in wechselnden Sprachen.

- **Texte:** Textdatei oder Einfügen; Leerzeile trennt Strophen, `[Refrain]` benennt sie und wiederholt sie, wenn darunter
  nichts steht. Setliste, lokal gespeichert. Es werden keine Liedtexte mitgeliefert.
- **Hören:** Cohere Nano über gleitende 6 s, etwa jede Sekunde. Die Sprache muss nicht eingestellt werden: Beide
  Cohere-Modelle lieferten im Test für Deutsch, Englisch und Spanisch mit jeder Spracheinstellung praktisch denselben Text
  (31.12.2026, gesprochen). Am Sprachwechsel fehlen einige Wörter, das Verfolgen muss Lücken aushalten.
- **Verfolgen:** unscharfer Abgleich der gehörten Wörter mit dem Text. Weiter geht es bevorzugt vorwärts; ein Sprung braucht
  mehrere eindeutige Wörter; bei Gleichstand (Refrain) gewinnt die nächste Stelle vorwärts; ohne Treffer bleibt die Anzeige stehen.
- **Anzeige:** aktuelle Zeile hervorgehoben, wahlweise scrollend oder strophenweise, große Schrift.
- **Handbetrieb:** Pfeiltasten und "Automatik aus" gehen immer.
- Während ein Song läuft, bekommt die Vortragserkennung Stille statt Ton. So wird nichts übersetzt, und die Zeit stimmt weiter.
- Unsicher bis zu einer echten Aufnahme: wie gut Gesang erkannt wird.

## Sicherheit

Bedienserver prüft `Host` und `Origin` (gegen fremde Webseiten im selben Browser). Texte werden nur als Text
eingefügt, nie als HTML. Dateien wählt man per Hochladen, Serverpfade nimmt die Weboberfläche nicht an.

## Übersetzung

Standard wird das Modell, das bei der Messung vom 31.12.2026 auf `fleurs_tune` und freier Rede am besten
abschneidet, unter kommerziell nutzbarer Lizenz. NLLB bleibt wählbar, mit Hinweis auf CC-BY-NC.
Der eigene Code steht unter AGPL-3.0-or-later (Vorgabe des Auftraggebers). Das verträgt sich mit Piper (GPL-3.0) und
erlaubt kommerzielle Nutzung. Wer eine geänderte Fassung über das Netz anbietet, muss deren Quelltext anbieten: Bedien-
und Zuhörerseite zeigen deshalb einen Link "Quelltext" (einstellbar für eigene Fassungen). Piper bleibt wegen der Größe ein
Zusatz (`[speech]`). Modelle und Stimmen haben eigene Lizenzen, siehe `THIRD_PARTY.md`.

## Glossar

Ein Eintrag hat einen Begriff, beliebig viele **Hörvarianten** und je Zielsprache eine feste Übersetzung:

```json
{"term": "LoRaWAN", "heard": ["Lora WAN", "Lohra-Wahn"], "translations": {"en": "LoRaWAN", "es": "LoRaWAN"}}
```

- **Hörvarianten** werden nur im fertigen Text und als ganze Wörter durch den Begriff ersetzt, bevor er angezeigt
  und übersetzt wird. Cohere nimmt keine Vokabularliste an (`docs/MODELLE.md`), deshalb geschieht es danach.
  Ohne Einträge bleibt der Text bitgleich. Das Original wird für die Prüfung mitgeführt.
- **Übersetzung:** Der Begriff geht als Platzhalter ins Modell und wird danach eingesetzt. Fehlt die Übersetzung
  für eine Sprache, bleibt der Begriff unverändert stehen.
- **Platzhalterform je Modell.** Die bisherige Form `⟦G0⟧` überlebt Opus-MT in 0 von 8 Sätzen, `XG0` in 8 von 8
  (Englisch und Spanisch, gemessen 31.12.2026). Fehlt ein Platzhalter in der Ausgabe, wird der Satz ohne Glossar neu
  übersetzt und eine Warnung gemeldet, statt „XG0" vorzulesen.
- **Bearbeiten** auf der Bedienseite als Tabelle, Änderungen gelten ab dem nächsten Satz. Import und Export als CSV.
- Das alte Format von `glossary.json` (FLORES-Codes) wird weiter gelesen.

## Prüfung

- Unit-Tests ohne GPU, Session mit Attrappen, Webserver mit Testclient, Seite einmal im Browser.
- Nach dem Verschieben: `fuse_file`- und Live-Ausgabe des ganzen Vortrags bitgleich mit dem Stand davor.
- `tests/test_e2e_real.py` wird auf die neue Session umgestellt.

## Vom Umsetzer entschieden (bitte beim Lesen prüfen)

- Zwei-Pass-Untertitel (`pipeline.py` usw.), `demos/`, `test_all.py`, `compare_quality.py` entfallen, sie bleiben in der Git-Historie.
- `pyramid`/`text`/`--raw` verschwinden aus dem Programm, die Dateien wandern nach `tools/compare/`.
- Server: Starlette + uvicorn. Fenster: pywebview. Python ab 3.10.
- Veröffentlichen (Push, Release) geschieht nur nach ausdrücklicher Zustimmung.
