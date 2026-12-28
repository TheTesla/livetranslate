# LiveTranslate

Zwei-Pass-Live-Untertitel mit Übersetzung, komplett lokal:

```
Mikrofon/Datei (16 kHz mono)
      │
      ▼
Silero-VAD (ONNX, CPU) ── Sprechstart/-ende-Ereignisse
      │
      ▼
Schnelles ASR (faster-whisper small, int8)        ← läuft alle ~0,6 s auf dem
      │                                             offenen Segment
      │  stabile Wörter (Prefix-Agreement)
      ├──→ LIVE-Untertitel: wächst Wort für Wort
      ├──→ LIVE-Übersetzung: NLLB-600M CT2, entprellt (0,7 s)
      │
      ▼
Segmentierer: Satzende (. ! ? …) ODER Pause ≥ 1 s
      │  schneidet das Original-Audio des Segments aus
      ▼
Langsames, genaueres ASR (faster-whisper medium)
      │  bekommt nur das fertige Audiosegment
      ├──→ FINAL-Untertitel: ersetzt die Wort-für-Wort-Zeile satzweise
      └──→ FINALE Übersetzung pro Zielsprache (+ Glossar protect-and-substitute)
```

Die Fehler des schnellen Modells propagieren **nicht** in den finalen Text —
das große Modell bekommt immer das Original-Audio, nie den Streaming-Text.

## Streaming-STT ohne Übersetzung (`livetranslate.py`)

Eigenständiges Skript (Standard: Cohere Transcribe 2, 24 s Kontext, Update alle 3 s). Der fertige
Text ist derselbe wie bei einer Datei-Transkription mit `fuse_file.py`. Details:
[docs/STREAMING.md](docs/STREAMING.md), Modellvergleich: [docs/MODELLE.md](docs/MODELLE.md).

```bash
.venv/bin/python livetranslate.py                                  # Mikrofon
.venv/bin/python livetranslate.py --fast                           # geringe Latenz, zweites Modell für die Vorschau
.venv/bin/python livetranslate.py --rolling                        # Text nach wenigen Sekunden endgültig, etwas ungenauer
.venv/bin/python livetranslate.py --rolling --speak en,es          # dazu Übersetzung, vorgelesen: Englisch links, Spanisch rechts
.venv/bin/python livetranslate.py --rolling --translate en,es      # Übersetzung nur als Text
.venv/bin/python livetranslate.py --rolling --speak en=5,es=7      # je Sprache ein Ausgabegerät (Nummern: python -m sounddevice)
.venv/bin/python livetranslate.py --model large-v3-turbo           # Whisper statt Cohere
.venv/bin/python fuse_file.py vortrag.wav --out text.txt           # Datei, so schnell wie möglich
```

## Installation

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .
# oder ohne Installation:
.venv/bin/pip install -r requirements.txt
```

Beim ersten Start werden geladen: Whisper `small` (~460 MB) und `medium`
(~1,5 GB) sowie NLLB-600M-CT2-int8 (~600 MB) aus dem HuggingFace-Cache.

## Nutzung

Mikrofon (Live):

```bash
.venv/bin/livetranslate                     # config.yaml verwenden
.venv/bin/livetranslate --targets eng_Latn,fra_Latn --pause 1.0
.venv/bin/livetranslate --fast-model base --final-model large-v3-turbo   # GPU-Tipp
```

Datei als Live-Stream (Smoke-Test, `--speed 0` = so schnell wie möglich):

```bash
.venv/bin/livetranslate-file test.wav --source de --targets eng_Latn
```

## Ausgabe

- Konsole: `[LIVE]`-Zeile wächst wortweise (Quelle + Live-Übersetzung),
  `[### reason]`-Blöcke sind die finalen Sätze mit Übersetzungen.
- `out/livetranslate.srt` — finale Quellsprache-Untertitel
- `out/livetranslate.<ziel>.srt` — finale Untertitel pro Zielsprache
- `out/transcript.jsonl` — jedes Partial- und Final-Event (für Auswertung)

## Konfiguration (`config.yaml`)

| Schlüssel | Bedeutung | Default |
|---|---|---|
| `segmenter.pause_finalize_s` | Pause, die ein Segment abschließt | `1.0` |
| `segmenter.sentence_finalize` | Satzzeichen schließen sofort ab | `true` |
| `fast_asr.model` / `final_asr.model` | Modellgrößen | `small` / `medium` |
| `fast_asr.recompute_interval_s` | Intervall der Partial-Dekodierung | `0.6` |
| `translation.live_debounce_s` | Mindestabstand Live-Übersetzungen | `0.7` |
| `languages.source` / `targets` | Quellsprache (ISO) / Ziele (FLORES-200) | `de` / `eng_Latn` |

GPU (RTX 4000): `final_asr: {model: large-v3-turbo, compute_type: float16,
device: cuda}` und `translation: {compute_type: float16, device: cuda}` —
dann sind auch `beam_size: 5` im Fast-Pass und kürzere Intervalle machbar.

## Glossar (`glossary.json`)

```json
{"glossary": {"LoRaWAN": {"eng_Latn": "LoRaWAN"}}}
```

Begriffe werden vor der Übersetzung per Platzhalter geschützt und danach
restauriert, damit NLLB sie nicht zerlegt. Die Begriffe dienen zusätzlich als
`initial_prompt` für die Whisper-Modelle.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q          # Einheiten + Pipeline-Stubs
.venv/bin/python -m pytest tests/test_core.py -q   # ohne Modell-Downloads
```

## Architektur-Entscheidungen

- **Stabile Wörter statt Rohhypothesen:** angezeigt wird nur der Präfix, dem
  zwei aufeinanderfolgende Dekodierläufe zustimmen (LocalAgreement-Prinzip) —
  der Untertitel wächst ruhig wortweise statt zu flackern.
- **Final-Pass asynchron:** das langsame Modell blockiert den Live-Pfad nie;
  die finale Zeile ersetzt die Live-Zeile, sobald sie da ist.
- **Audio-Segment statt Text:** der Final-Pass re-dekodiert das Original-Audio
  des Segments (Satzanfang/-ende aus dem Segmentierer).
- **Ein Übersetzungsmodell für alle Ziele:** NLLB bekommt die Zielsprache als
  Decoder-Präfix pro Aufruf — kein Modellwechsel, keine Modellkopien.
