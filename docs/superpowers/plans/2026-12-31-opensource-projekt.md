# LiveTranslate als Open-Source-Projekt: Umsetzungsplan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ein installierbares Programm `livetranslate` mit Kommandozeile, WebUI, optionalem Fenster, Glossar und Plugins für Zuhörer und Songs.

**Architecture:** Eine `Session` verbindet Erkennung, Glossar, Übersetzung und Stimme und meldet Ereignisse. Kommandozeile, Webserver, Fenster und Plugins lesen nur diese Ereignisse. Die Erkennungsmodule werden verschoben, nicht verändert.

**Tech Stack:** Python ≥ 3.10, transcribe-cpp, faster-whisper, CTranslate2 + sentencepiece (Opus-MT), Piper (optional), Starlette + uvicorn, pywebview, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-31-opensource-projekt-design.md`

## Global Constraints

- Fertiger Text bleibt ohne Glossar bitgleich mit `bench_stream/vortrag_16k.cohere.vor-umbau.txt` (5365 Wörter).
- Fertiger Text wird nie geändert. Zeit kommt aus der Sample-Zahl, nie aus der Wanduhr.
- `decode_options()` bleibt die einzige Stelle für Whisper-Optionen.
- Bedienserver nur auf `127.0.0.1`. Nur der Zuhörerserver darf ins WLAN.
- Eigener Code AGPL-3.0-or-later (`license = "AGPL-3.0-or-later"`). Piper (GPL-3.0) nur über `[speech]`, NLLB (CC-BY-NC) nur auf ausdrückliche Wahl.
- Bedien- und Zuhörerseite zeigen den Link "Quelltext" aus `paths.source_url() -> str` (`$LIVETRANSLATE_SOURCE_URL`, sonst das GitHub-Repository).
- Seiten ohne CDN und ohne Build-Schritt. Texte nur über `textContent`.
- Kommentare, Ausgaben und Oberfläche deutsch; README deutsch und englisch.
- Kein Push, kein Release ohne Zustimmung. GPU-Läufe nacheinander.

## Review Focus

1. Zusatz nicht installiert (`[speech]`, `[web]`, `[gui]`): eine Zeile mit dem `pip install`-Befehl, kein Traceback. → Aufgabe 7
2. Mikrofon fehlt oder wird abgezogen: Ereignis `error`, Session endet sauber und lässt sich neu starten. → Aufgabe 6
3. Seite während des Vortrags neu geladen oder zweites Fenster: bisheriger Text ist vollständig da, nichts doppelt. → Aufgabe 8
4. Glossarbegriff mit Sonderzeichen, Überschneidung ("Lora"/"LoRaWAN") oder leerer Übersetzung: längster gewinnt, nie ein Platzhalter in der Ausgabe. → Aufgabe 3
5. Langsamer oder schlafender Zuhörer: hält weder Session noch andere Zuhörer auf. → Aufgabe 10

---

### Task 1: Paket ordnen

**Files:**
- Move: `seek_stream.py`, `cohere_step.py`, `rolling.py`, `fast_preview.py`, `fuse.py` → `livetranslate/asr/`; `livetranslate/cuda.py` → `livetranslate/asr/cuda.py`; `pyramid_stitch.py`, `text_stitch.py` samt Tests → `tools/compare/`
- Create: `livetranslate/paths.py`, `livetranslate/audio.py` (ersetzt das alte), `LICENSE`, `THIRD_PARTY.md`
- Modify: `pyproject.toml`, `tools/*.py`, `tests/test_{seek,cohere,rolling,fast_preview,fuse,step_cache}.py`, `fuse_file.py`
- Delete: Zwei-Pass-Module (`pipeline, cli, asr, segmenter, segmenter2, subtitles, config, interfaces, stt_stream, final_asr, audio_buffer, audio_source`), `demos/`, `test_all.py`, `compare_quality.py`, `config.yaml`, `requirements.txt`, zugehörige Tests

**Interfaces (Produces):**
- `paths.model_dir() -> Path`: `$LIVETRANSLATE_MODELS`, sonst `<repo>/models` falls vorhanden, sonst `~/.cache/livetranslate/models`
- `paths.source_url() -> str`
- `audio.load_audio(path) -> np.ndarray` (float32, 16 kHz, mono; unverändert aus `tools/audio_io.py`)
- `audio.devices() -> list[Device]`, `Device(id: int, name: str, inputs: int, outputs: int, default_in: bool, default_out: bool)`
- `audio.Microphone(callback, device=None)`, `audio.FileStream(path, speed, callback, eof)`: beide `start()`, `stop()`
- Zusätze: `translate` = ctranslate2, sentencepiece; `speech` = piper-tts, sounddevice; `web` = starlette, uvicorn, websockets, python-multipart; `gui` = web + pywebview; `audience` = web + segno; `dev` = pytest, httpx, ruff

- [ ] Test `tests/test_paths.py`: `test_model_dir_env_wins`, `test_model_dir_falls_back_to_cache`; `tests/test_audio.py`: `test_wav_44k_stereo_becomes_16k_mono_float32`
- [ ] Verschieben mit `git mv`, Importe auf `livetranslate.asr.*` umstellen, Logikzeilen nicht anfassen (`git diff -M` zeigt in den fünf Modulen nur Import- und Pfadzeilen)
- [ ] `pytest tests -q`: alle verbliebenen Tests grün; `pip install -e .` in frischem venv gelingt
- [ ] Offline-Lauf des Vortrags mit `cmp` gegen die Referenz: keine Ausgabe
- [ ] Commit

### Task 2: Übersetzer

**Files:** Create `livetranslate/translate/{__init__,opus,nllb}.py`; Delete `livetranslate/translate.py`; Test `tests/test_translate.py`; Modify `tools/eval_translate.py`

**Interfaces (Produces):**
- `Translator` (Protocol): `placeholder: str` (Format mit `{}`), `load() -> None`, `translate(text: str, targets: list[str]) -> list[str]` mit ISO-Kürzeln
- `create(name: str, source: str, targets: list[str]) -> Translator`; `targets_for(name, source) -> list[str]`
- Opus: `gaudi/opus-mt-{source}-{ziel}-ctranslate2`, feste Revision je Modell, Beam 4, `placeholder="XG{}"`; NLLB: Lizenzhinweis beim Laden
- Bei besserem Messergebnis eines anderen Kandidaten kommt er als weitere Datei mit derselben Schnittstelle dazu und wird Standard

- [ ] Tests: `test_unknown_pair_names_available_languages` (`ValueError`, Text nennt "en, es, fr, it"), `test_targets_keep_order`, `test_empty_text_stays_empty`
- [ ] GPU-frei, echtes Modell (`real_models`): `"wo diese Frage durchaus weiterhin umstritten ist."` → en enthält "question", nicht "Commission"
- [ ] `tools/eval_translate.py --model opus`: en ≥ 67, es ≥ 50 chrF; Commit

### Task 3: Glossar

**Files:** Create `livetranslate/glossary.py`; Test `tests/test_glossary.py`

**Interfaces (Produces):**
- `Entry(term: str, heard: tuple[str, ...] = (), translations: dict[str, str] = {})`
- `Glossary(entries)`: `correct(words: list[TimedWord]) -> list[TimedWord]`, `protect(text, placeholder) -> tuple[str, dict[str, Entry]]`, `restore(text, used, lang) -> str | None` (`None`: Platzhalter fehlt oder ist doppelt)
- `Glossary.load(path)`, `.save(path)` (über temporäre Datei, dann umbenennen), `.from_csv(text)`, `.to_csv() -> str`
- `GlossaryTranslator(inner: Translator, glossary, warn)`: gleiche Schnittstelle; bei `None` Satz ohne Glossar neu übersetzen und `warn(str)`

- [ ] Tests: `test_heard_variant_of_two_words_becomes_one_word_with_joined_time`, `test_only_whole_words`, `test_empty_glossary_returns_same_words`, `test_longest_term_wins`, `test_regex_characters_in_term` ("C++"), `test_missing_translation_keeps_term`, `test_lost_placeholder_retries_without_glossary_and_warns`, `test_old_flores_format_is_read`, `test_csv_round_trip`, `test_text_that_already_contains_XG0`
- [ ] Umsetzen, Tests grün, Commit

### Task 4: Sprachausgabe

**Files:** Create `livetranslate/speech.py` (aus `interpret.py`: `SentenceSplitter`, `Speaker`, `WavFile`, `PiperTts`, `Voice`, `speed_for`); Delete `interpret.py`; Test `tests/test_speech.py` (aus `test_interpret.py`)

**Interfaces (Produces):**
- `VOICES: dict[str, str]` für en, es, fr, it; Stimmen mit Lizenz in `THIRD_PARTY.md`
- `Voice(lang, tts, sinks, stop)`: mehrere Senken, damit Plugins den Ton mitbekommen; Senke = `play(lang, audio)`, `wait(lang, below_s, stop)`, `start()`, `stop()`
- `open_sinks(speak: dict[str, str], rates) -> list[Sink]`

- [ ] Vorhandene Tests umziehen und grün halten; neu: `test_failing_sink_does_not_silence_the_other`
- [ ] Commit

### Task 5: Export

**Files:** Create `livetranslate/export.py`; Test `tests/test_export.py`

**Interfaces (Produces):** `Line(start: float, end: float, text: str, translations: dict[str, str])`; `to_text(lines, lang=None) -> str`; `to_srt(lines, lang=None) -> str`

- [ ] Tests: `test_srt_time_format` (`3661.5` → `01:01:01,500`), `test_srt_never_overlaps`, `test_missing_translation_is_skipped`; umsetzen; Commit

### Task 6: Session

**Files:** Create `livetranslate/session.py`; Test `tests/test_session.py`

**Interfaces (Produces):**
- `Settings` (dataclass): `mode: "accurate"|"fast"|"rolling"`, `model="cohere"`, `device="cuda"`, `language="de"`, `update: float|None`, `context=24.0`, `source: str|None` (Datei, sonst Mikrofon), `mic: int|None`, `speed=1.0`, `translate: list[str]`, `translator="opus"`, `speak: dict[str, str]`, `fuse=""`, `weight=1.0`; `validate()` wirft `ValueError` mit deutschem Text
- `Event(kind, data: dict)`, `kind` ∈ `state, preview, final, translation, audio, warning, error`; `state` ∈ `loading, running, stopping, stopped`
- `Session(settings, glossary, factory=ModelFactory())`: `start()`, `stop(drain: bool = True)`, `subscribe(callback) -> unsubscribe`, `lines: list[Line]`, `state: str`
- `Session.tap(callback) -> untap`, `Session.hold: bool`; `mode` kennt zusätzlich `"listen"` (nur Ton)
- `ModelFactory`: `streamer(settings)`, `preview(settings)`, `translator(settings)`, `tts(lang)`; Tests setzen Attrappen ein

- [ ] Tests mit Attrappen: `test_events_in_order_for_a_file`, `test_final_text_equals_streamer_text`, `test_dropped_chunks_raise_warning_with_seconds`, `test_microphone_failure_reports_error_and_session_can_restart`, `test_stop_without_drain_silences_speech`, `test_slow_subscriber_does_not_block_recognition`, `test_one_failed_sentence_does_not_stop_the_rest`, `test_hold_feeds_silence_and_keeps_time`
- [ ] Ablauf aus `livetranslate.py` (Schleife ab `chunk_q`) übernehmen, Rückstandsregeln unverändert (`preview` nur bei leerer Queue, `resync` bei höchstens 2)
- [ ] Tests grün, Commit

### Task 7: Kommandozeile

**Files:** Create `livetranslate/cli.py`, `livetranslate/__main__.py`; Delete `livetranslate.py`, `fuse_file.py`; Test `tests/test_cli.py`; Modify `tools/latency.py`

**Interfaces:** Consumes `Session`, `Settings`, `Glossary`. Produces `main(argv=None) -> int`; Unterbefehle `live` (Standard), `file`, `web`, `gui`, `devices`. Bisherige Optionen bleiben (`--rolling`, `--fast`, `--file`, `--speed`, `--translate`, `--speak`, `--out`, `--fuse`, `--model`, `--update`, `--context`), neu `--glossary`, `--translator`, `--srt`. `--stitch` und `--raw` entfallen.

- [ ] Tests: `test_live_is_default`, `test_missing_extra_prints_install_command` (Exitcode 2, Text enthält `pip install "livetranslate[speech]"`), `test_out_writes_text_and_translations`, `test_bad_option_combination_exits_2`
- [ ] Umsetzen; `livetranslate --file testaudio/test2.wav --rolling --speak en=/tmp/x.wav` liefert Ton; Commit

### Task 8: Webserver

**Files:** Create `livetranslate/web/{__init__,server,hub}.py`; Test `tests/test_web.py`

**Interfaces (Produces):**
- `create_app(controller: Controller) -> Starlette`; `Controller`: hält höchstens eine `Session`, `glossary`, `subscribe`
- `GET /api/state` (Zustand, Zeilen, Einstellungen, letzte Ereignisnummer), `GET /api/devices`, `POST /api/start`, `POST /api/stop`, `POST /api/upload`, `GET|PUT /api/glossary`, `GET|POST /api/glossary.csv`, `GET /api/export?format=txt|srt&lang=`, `WS /ws?after=N`
- Jedes Ereignis hat eine laufende Nummer `id`; `hub.Hub(limit=5000)` spielt ab `after` nach, je Verbindung eine begrenzte Queue; volle Queue trennt die Verbindung

- [ ] Tests (Starlette `TestClient`): `test_reload_gets_all_text_without_duplicates`, `test_foreign_origin_is_rejected` (403, auch WebSocket), `test_foreign_host_is_rejected`, `test_second_start_is_409`, `test_path_in_start_request_is_rejected`, `test_upload_over_limit_is_413` (2 GB), `test_slow_client_is_dropped`
- [ ] Umsetzen, Tests grün, Commit

### Task 9: Bedienseite und Fenster

**Files:** Create `livetranslate/web/static/{index.html,app.js,style.css}`, `livetranslate/gui.py`; Test `tests/test_gui.py`

**Interfaces:** Consumes die API aus Aufgabe 8. Produces `gui.run(port: int = 0) -> int`: Server im Thread, Fenster davor, Schließen beendet Session und Server.

Aufbau nach der Skizze im Entwurf: Quelle, Verfahren (Genau / Schnelle Vorschau / Schnell endgültig), Sprachen, Ausgabegerät je Sprache, Start/Stopp, Glossar-Tabelle, Export; Vorschau grau; Warnleiste; hell und dunkel; ab 360 px Breite nutzbar; nur mitscrollen, wenn man unten ist.

- [ ] Test `test_source_link_is_shown` (Adresse kommt aus `/api/state`), `test_static_pages_load_nothing_external` (kein `http://`, `https://`, `innerHTML` in `static/`), `test_window_close_stops_session`
- [ ] Umsetzen; im Browser prüfen: Datei starten, neu laden, Glossar ändern, SRT laden, Bildschirmfoto hell und dunkel; Commit

### Task 10: Plugin für Zuhörer

**Files:** Create `livetranslate/plugins/__init__.py`, `livetranslate/plugins/audience/{__init__,server}.py`, `.../static/{index.html,app.js,style.css}`; Modify `cli.py`, `web/server.py`, `app.js`; Test `tests/test_audience.py`

**Interfaces (Produces):**
- `Plugin` (Protocol): `name`, `title`, `start(controller, options: dict) -> dict`, `stop()`; `discover() -> dict[str, EntryPoint]` über `livetranslate.plugins`, geladen erst beim Einschalten
- `livetranslate web --audience [--audience-port 8766]`; `start()` liefert `{"url", "qr_svg"}`
- Zuhörerserver: `GET /`, `WS /ws?lang=en`, `GET /audio/{id}.wav`; sonst 404. Ton je Satz, die letzten 50 Sätze im Speicher

- [ ] Tests: `test_not_loaded_unless_enabled`, `test_has_no_control_routes` (`/api/start` → 404), `test_sleeping_listener_does_not_block_others`, `test_operator_stays_on_localhost_with_audience_on`, `test_broken_plugin_does_not_stop_the_web_ui`
- [ ] Umsetzen; mit Handybreite im Browser prüfen; Commit

### Task 11: Plugin für Songs

**Files:** Create `livetranslate/plugins/songs/{__init__,lyrics,follower,server}.py`, `.../static/{index.html,app.js,style.css}`, `tools/eval_songs.py`; Test `tests/test_songs.py`

**Interfaces:**
- Consumes: `Session.tap(callback) -> untap` (jeder Chunk als float32), `Session.hold: bool` (Erkennung bekommt Stille), `Settings.mode="listen"` (nur Ton, keine Erkennung); alle drei in Aufgabe 6
- Produces: `Song(title, stanzas: list[Stanza])`, `Stanza(name, lang, lines: list[str])`, `parse(text) -> Song`; `Follower(song)`: `hear(words: list[str]) -> Position | None`, `move(lines: int)`, `goto(line: int)`, `auto: bool`; `Position(stanza: int, line: int, confidence: float)`

- [ ] Tests lyrics: `test_blank_line_splits_stanzas`, `test_empty_named_chorus_repeats_first_one`, `test_language_is_guessed_per_stanza`
- [ ] Tests follower: `test_follows_song_in_three_languages`, `test_half_of_the_words_missing`, `test_repeated_chorus_takes_the_next_one`, `test_unrelated_speech_does_not_move`, `test_jump_back_needs_several_words`, `test_manual_move_wins_over_hearing`, `test_skipped_stanza_is_found_again`
- [ ] Umsetzen; `tools/eval_songs.py AUDIO TEXT` misst Anteil der Zeit auf der richtigen Zeile, mit vorgelesenem und, soweit frei verfügbar, gesungenem Material
- [ ] Seite im Browser prüfen, Pfeiltasten, beide Anzeigearten; Commit

### Task 12: Projektdateien

**Files:** Create `README.md` (deutsch, neu), `README.en.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md`, `docs/PLUGINS.md`, `.github/workflows/ci.yml`, `.github/ISSUE_TEMPLATE/bug.yml`; Modify `AGENTS.md`, `docs/STREAMING.md`, `docs/MODELLE.md`; Move `PROJECT_HISTORY.md` → `docs/`

- [ ] README: was es kann, Bildschirmfoto, Installation, drei Startbefehle, Links/rechts und zwei Geräte, Hardware, Grenzen (Fehlerquote, Verzögerung), Lizenzen der Modelle
- [ ] CI: Python 3.10 und 3.12, `ruff check`, `pytest -m "not real_models"`, Paket bauen
- [ ] Messwerte nachtragen: Cohere bitgleich über 33 min, Übersetzungsvergleich, Platzhaltertest
- [ ] Alle Befehle aus der README einmal in frischem venv ausführen; Commit

### Task 13: AppImage und Release

**Files:** Create `packaging/appimage/{build.sh,AppRun,livetranslate.desktop,livetranslate.svg}`, `.github/workflows/release.yml`; Test `tests/test_appimage.sh`

**Interfaces:** Consumes `livetranslate web`, `livetranslate gui`. Produces `packaging/appimage/build.sh [VERSION]` → `dist/LiveTranslate-VERSION-x86_64.AppImage` plus `.sha256`.

- Inhalt: eigenständiges Python 3.12, Paket mit `[translate,speech,web,audience]`; kein PyTorch, keine Modelle, keine CUDA-Bibliotheken. Cohere rechnet über Vulkan oder CPU.
- Doppelklick (ohne Argumente): Bedienseite starten und im Browser öffnen. Mit Argumenten: Kommandozeile.
- Modelle werden beim ersten Start geladen, mit Größenangabe und Fortschritt auf der Bedienseite.
- Workflow bei Tag `v*`: Tests, AppImage bauen, starten und `/api/state` abfragen, dann Release mit AppImage und Prüfsumme. Actions auf Commit-Hashes festgelegt, `contents: write` nur im Release-Schritt.

- pip: derselbe Workflow baut Wheel und sdist, prüft sie mit `twine check` und in einem leeren venv, hängt sie ans Release und lädt sie über Trusted Publishing (Umgebung `pypi`, ohne Passwort im Repository) zu PyPI hoch. Das Hochladen läuft erst, wenn der Auftraggeber PyPI eingerichtet und die Variable `PYPI_ENABLED` gesetzt hat.

- [ ] `tests/test_appimage.sh DATEI`: `--version` stimmt, `web --port 0 --no-browser` antwortet auf `/api/state`, Beenden mit SIGTERM hinterlässt keinen Prozess
- [ ] Lokal bauen und testen; Workflow-Datei mit `actionlint` prüfen; Commit

### Task 14: Abnahme

- [ ] Live-Lauf des ganzen Vortrags mit `--speed 2` ohne verworfene Chunks, `cmp` gegen die Referenz: keine Ausgabe
- [ ] `tests/test_e2e_real.py` auf die Session umgestellt und grün
- [ ] `latency.py` vor und nach dem Umbau auf ruhigem Rechner: Median höchstens 10 % langsamer
- [ ] Prüfung des ganzen Branches, Befunde beheben, Ergebnis mit offenen Punkten berichten
