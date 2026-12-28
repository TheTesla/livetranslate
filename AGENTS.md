# LiveTranslate: Anleitung für KI-Agenten

Lokale Live-Transkription (Deutsch), später mit Übersetzung (`IDEA.md`: "streamSTT and maybe
late translate"). Code-Kommentare, Doku und Ausgaben sind deutsch.

## Zwei getrennte Programme

| | Einstieg | Verfahren |
|---|---|---|
| **Streaming-STT** (aktueller Schwerpunkt) | `livetranslate.py` | Cohere Transcribe 2 oder Whisper, `seek_stream.py` |
| Zwei-Pass-Untertitel + Übersetzung | Paket `livetranslate/` (`cli.py` → `pipeline.py`) | VAD, schnelles + genaues Modell, NLLB; siehe `README.md` |

Beide teilen nur `livetranslate/translate.py`. `livetranslate/stt_stream.py`, `segmenter2.py`, `final_asr.py` und
`audio_buffer.py` sind der modulare Zwischenstand der Demos 01–03, `pipeline.py` nutzt sie nicht.
Achtung Namensgleichheit: `livetranslate.py` (Skript) und `livetranslate/` (Paket).
`import livetranslate` liefert das Paket.

## Streaming-STT: Dateien

- `seek_stream.py`: `SeekStreamer` (Fensterlogik, ohne Modell testbar), `WhisperStep` (ein Offline-Schritt)
- `cohere_step.py`: Standardmodell, schneidet an Sprechpausen; live und offline bitgleich
- `fast_preview.py`: schnelle Vorschau mit Cohere Nano (`--fast`); Latenz messen: `tools/latency.py`
- `rolling.py`: schnell endgültiger Text aus gleitenden 14-s-Fenstern (`--rolling`); Logik ohne GPU
  prüfen: `tools/eval_rolling.py`; Kontextbedarf: `tools/context_test.py`
- `interpret.py`: Übersetzung (NLLB) und Sprachausgabe (Piper) des fertigen Textes (`--translate`,
  `--speak`), auf der CPU; Übersetzungsqualität: `tools/eval_translate.py`
- `fuse.py`: Fusion mehrerer Modelle (`--fuse`), Modellangaben (`ModelSpec`); `fuse_file.py`: Datei-Variante
- `tools/make_fleurs.py`, `error_classes.py`, `oracle.py`, `compare_models.py`: Messen gegen geprüften Text
- `pyramid_stitch.py`, `text_stitch.py`: Vergleichsverfahren mit gleitenden Fenstern
- `tools/bench_live.py`: live gegen nicht-live, prüft das 1-%-Ziel;
  Dekodierschritte liegen in `bench_stream/steps.jsonl` (`tools/step_cache.py`), Logik-Änderungen
  brauchen die GPU daher nur für neue Fenster
- `tools/diff_live.py`: zeigt Zeitstellen der Abweichungen, ohne GPU
- `tools/metrics.py`: WER nach Fehlerart, doppelte und verwürfelte Wörter

Konzept, Messwerte und Fallstricke: `docs/STREAMING.md`; Modellwahl: `docs/MODELLE.md`. Vor Änderungen am Streaming lesen.

## Befehle

```bash
.venv/bin/python -m pytest tests -q --ignore=tests/test_e2e_real.py   # Sekunden, ohne GPU
.venv/bin/python -m pytest tests/test_e2e_real.py -q                  # echte Modelle, GPU
.venv/bin/python tools/bench_live.py testaudio/vortrag_16k.wav --limit 200  # schnell, nur Plausibilität
.venv/bin/python tools/bench_live.py testaudio/vortrag_16k.wav        # maßgeblich, mehrere Minuten
.venv/bin/python livetranslate.py --file testaudio/test2.wav          # Live-Pfad ohne Mikrofon
```

## Regeln

1. **Ziel:** bei `--context 24 --update 3` weniger als 1 % WER gegenüber demselben Modell mit
   denselben Optionen über das ganze Audio. Gemessen am kompletten Vortrag.
2. Fertiger Text wird nie geändert. Nur die Vorschau darf sich ändern.
3. Zeit kommt aus der Sample-Zahl, nie aus der Wanduhr (`demos/06_backlog_repro.py`).
4. Live und offline benutzen dieselbe Funktion `decode_options()`. Optionen nur dort ändern.
5. Testaudio nicht umkodieren (`ffmpeg` schreibt ohne Angabe 16 Bit): Live und offline müssen
   bitgleiches Audio bekommen, sonst ist der Vergleich ungültig.
6. Änderungen am Streaming mit `bench_live.py` belegen; Unit-Tests allein zeigen keine Textqualität.

7. Einstellungen nur auf `fleurs_tune` wählen, nie auf `test` oder `holdout`. Rohe WER ist die Hauptzahl,
   die Fehlerklassen erklären sie nur.

## Umgebung

- NVIDIA T550, 4 GB: nur EIN großes Modell gleichzeitig, GPU-Läufe nacheinander, `int8_float16`.
- CUDA-12-Bibliotheken müssen vor `ctranslate2` geladen werden: `livetranslate/cuda.py`.
- Audio mit `tools/audio_io.py` laden. Dateipfade direkt an `transcribe()` zu geben scheitert an der
  installierten PyAV-Version (`metadata_errors`).
- `seek_stream.decode_step` greift in Interna von faster-whisper 1.2.1 ein. Nach einem Update
  `bench_live.py` laufen lassen.
- Git: gearbeitet wird direkt in diesem Repository. `.venv`, `models`, `testaudio`, `bench_stream` und private
  Transkripte liegen nur lokal (`.gitignore`), sie sind also nicht über Git gesichert.
