# LiveTranslate: Anleitung für KI-Agenten und alle, die mitentwickeln

Lokale Live-Transkription mit Übersetzung und Sprachausgabe. Code-Kommentare, Doku und Ausgaben sind deutsch.
Was das Programm kann und wie man es benutzt: `README.md`. Einstieg ins Mitmachen: `CONTRIBUTING.md`.

## Aufbau

Kommandozeile, Bedienseite und Plugins steuern alle dieselbe `Session` und lesen ihre Ereignisse.

```
livetranslate/
  cli.py  gui.py            Einstiege
  session.py                eine Aufnahme: Ton -> Erkennung -> Glossar -> Übersetzung -> Stimme; Liste aller Ereignisse
  audio.py  speech.py       Mikrofon und Dateien; Sätze schneiden, Piper, Ausgabegeräte
  offline.py  export.py     Datei transkribieren; Text und SRT
  langid.py                 Sprache je Satz am Text erkennen (--language auto)
  project.py  profiles.py   Aufnahme als Projektordner; gespeicherte Einstellungen
  glossary.py               Hörvarianten korrigieren, Begriffe beim Übersetzen schützen
  translate/                opus (Standard), hymt (über Ollama), nllb
  download.py  paths.py     Modelle in fester Fassung laden; Ordner und Umgebungsvariablen
  asr/                      Erkennung, siehe unten
  web/                      Bedienserver (nur 127.0.0.1): server, controller, hub, static
  plugins/                  audience (Zuhörerseite), songs (Liedtexte); eigene: docs/PLUGINS.md
```

Erkennung (`livetranslate/asr/`):

- `seek_stream.py`: `SeekStreamer` (Fensterlogik, ohne Modell testbar), `WhisperStep` (ein Offline-Schritt)
- `cohere_step.py`: Standardmodell, schneidet an Sprechpausen; live und offline bitgleich
- `rolling.py`: schnell endgültiger Text aus gleitenden 14-s-Fenstern (`--rolling`); Logik ohne GPU
  prüfen: `tools/eval_rolling.py`; Kontextbedarf: `tools/context_test.py`
- `fast_preview.py`: schnelle Vorschau mit Cohere Nano (`--fast`)
- `fuse.py`: Fusion mehrerer Modelle (`--fuse`), Modellangaben (`ModelSpec`)

Messen (`tools/`):

- `bench_live.py`: live gegen nicht-live, prüft das 1-%-Ziel; Dekodierschritte liegen in `bench_stream/steps.jsonl`
  (`step_cache.py`), Logik-Änderungen brauchen die GPU daher nur für neue Fenster
- `diff_live.py`: Zeitstellen der Abweichungen, ohne GPU; `metrics.py`: WER nach Fehlerart, doppelte und verwürfelte Wörter
- `latency.py`: Verzögerung; `eval_translate.py`: Übersetzung; `eval_songs.py`: folgt die Songseite dem Gesang?
- `make_fleurs.py`, `error_classes.py`, `oracle.py`, `compare_models.py`: Messen gegen geprüften Text
- `compare/`: Vergleichsverfahren mit gleitenden Fenstern

Konzept, Messwerte und Fallstricke: `docs/STREAMING.md`; Modellwahl: `docs/MODELLE.md`. Vor Änderungen am Streaming lesen.

## Befehle

```bash
.venv/bin/python -m pytest tests -q -n 6 -m "not real_models"         # Sekunden, ohne GPU
.venv/bin/python -m pytest tests -q -m real_models                    # echte Modelle, GPU
.venv/bin/ruff check .
.venv/bin/python tools/bench_live.py testaudio/vortrag_16k.wav --limit 200  # schnell, nur Plausibilität
.venv/bin/python tools/bench_live.py testaudio/vortrag_16k.wav        # maßgeblich, mehrere Minuten
.venv/bin/python -m livetranslate --file testaudio/test2.wav          # Live-Pfad ohne Mikrofon
packaging/appimage/build.sh && packaging/appimage/test.sh dist/*.AppImage
# MSI: nur unter Windows, packaging/windows/{build,test}.ps1; sonst GitHub Actions -> Release -> Run workflow
```

## Regeln

1. **Ziel:** bei `--context 24 --update 3` weniger als 1 % WER gegenüber demselben Modell mit
   denselben Optionen über das ganze Audio. Gemessen am kompletten Vortrag.
2. Fertiger Text wird nie geändert. Nur die Vorschau darf sich ändern.
3. Zeit kommt aus der Sample-Zahl, nie aus der Wanduhr.
4. Live und offline benutzen dieselbe Funktion `decode_options()`. Optionen nur dort ändern.
5. Testaudio nicht umkodieren (`ffmpeg` schreibt ohne Angabe 16 Bit): Live und offline müssen
   bitgleiches Audio bekommen, sonst ist der Vergleich ungültig.
6. Änderungen am Streaming mit `bench_live.py` belegen; Unit-Tests allein zeigen keine Textqualität.
7. Einstellungen nur auf `fleurs_tune` wählen, nie auf `test` oder `holdout`. Rohe WER ist die Hauptzahl,
   die Fehlerklassen erklären sie nur.
8. Der Bedienserver bleibt auf `127.0.0.1`. Nur die Zuhörerseite darf ins Netz, und sie kann nur lesen.
9. Texte kommen in den Seiten nur über `textContent` an, nichts wird von fremden Servern geladen.
10. Schwere und wählbare Pakete erst in der Funktion importieren und bei Fehlen `MissingExtra` werfen.

## Umgebung

- NVIDIA T550, 4 GB: nur EIN großes Modell gleichzeitig, GPU-Läufe nacheinander, `int8_float16`.
- CUDA-12-Bibliotheken müssen vor `ctranslate2` geladen werden: `livetranslate/asr/cuda.py`.
- Audio mit `livetranslate.audio.load_audio` laden. Dateipfade direkt an `transcribe()` zu geben scheitert an der
  installierten PyAV-Version (`metadata_errors`).
- `seek_stream.decode_step` greift in Interna von faster-whisper 1.2.1 ein. Nach einem Update
  `bench_live.py` laufen lassen.
- Git: gearbeitet wird direkt in diesem Repository. `.venv`, `models`, `testaudio`, `bench_stream` und private
  Transkripte liegen nur lokal (`.gitignore`), sie sind also nicht über Git gesichert.
