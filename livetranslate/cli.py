"""Kommandozeile.

  livetranslate                             Mikrofon mitschreiben
  livetranslate --rolling --speak en,es     übersetzen und vorlesen: Englisch links, Spanisch rechts
  livetranslate file vortrag.wav --srt v.srt
  livetranslate web                         Bedienung im Browser
  livetranslate gui                         dieselbe Oberfläche im eigenen Fenster
  livetranslate devices                     Ein- und Ausgabegeräte
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from livetranslate import __version__, langid, profiles, project, translate
from livetranslate.asr.fuse import DEFAULT_MODELS, ModelSpec
from livetranslate.export import Line, to_srt, to_text
from livetranslate.extras import MissingExtra
from livetranslate.glossary import Glossary, GlossaryTranslator
from livetranslate.offline import transcribe
from livetranslate.paths import config_dir
from livetranslate.session import ModelFactory, Session, Settings
from livetranslate.speech import SentenceSplitter, parse_targets

COMMANDS = ("live", "file", "web", "gui", "devices")


def _parser(defaults: dict | None = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="livetranslate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"livetranslate {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="BEFEHL")

    text = argparse.ArgumentParser(add_help=False)
    text.add_argument("--language", default="de", help="gesprochene Sprache (Standard: de); auto: je Satz erkennen (de, en, es, fr)")
    text.add_argument("--translate", default="", metavar="en,es", help="Text satzweise übersetzen")
    text.add_argument("--translator", default="opus", choices=translate.names(),
                      help="opus: schnell; hy-mt3: genauer, braucht Ollama; nllb: nur nichtkommerziell")
    text.add_argument("--glossary", metavar="DATEI", help="Glossar (.json oder .csv); Standard: das der Bedienseite")
    text.add_argument("--out", metavar="DATEI", help="fertigen Text schreiben, Übersetzungen als DATEI.en.txt")
    text.add_argument("--srt", metavar="DATEI", help="Untertitel schreiben, Übersetzungen als DATEI.en.srt")

    live = sub.add_parser("live", parents=[text], help="live mitschreiben (Standard)")
    live.add_argument("--rolling", action="store_true",
                      help="Text schon nach wenigen Sekunden endgültig, etwas ungenauer; am besten für Übersetzung")
    live.add_argument("--fast", action="store_true", help="ein kleines Zweitmodell liefert schneller eine Vorschau")
    live.add_argument("--speak", default="", metavar="en,es",
                      help="Übersetzung vorlesen. Zwei Sprachen auf einem Gerät: links und rechts. en=GERÄT wählt ein "
                           "Ausgabegerät (Nummer oder Name), en=datei.wav schreibt in eine Datei")
    live.add_argument("--project", metavar="NAME", help="alles in einem Ordner speichern: ~/LiveTranslate/NAME/DATUM_ZEIT/")
    live.add_argument("--save", default=",".join(project.PARTS), metavar="TEILE", help="was ins Projekt kommt (Standard: alles): "
                      "audio, text, translations, speech")
    live.add_argument("--profile", metavar="NAME", help="auf der Bedienseite gespeicherte Einstellungen; Angaben hier gehen vor")
    live.add_argument("--file", metavar="AUDIO", help="Audiodatei in Echtzeit statt Mikrofon")
    live.add_argument("--speed", type=float, default=1.0, help="Tempo für --file (1 = Echtzeit)")
    live.add_argument("--mic", type=int, help="Eingabegerät, siehe: livetranslate devices")
    live.add_argument("--model", default=DEFAULT_MODELS, help="cohere (am genauesten) oder ein Whisper-Modell")
    live.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cuda: beste Grafikkarte")
    live.add_argument("--fast-device", default="cuda", choices=["cuda", "igpu", "cpu"])
    live.add_argument("--compute", choices=["int8_float16", "int8", "float16", "float32"], help="nur Whisper")
    live.add_argument("--update", type=float, help="Takt in Sekunden (Standard 3; --rolling 2; --fast 0.5)")
    live.add_argument("--context", type=float, default=24.0, help="Fensterlänge in Sekunden")
    live.add_argument("--fuse", default="", help="Zusatzmodelle: name[@cpu][:compute][:bN][:wGewicht], mit Komma getrennt")
    live.add_argument("--weight", type=float, default=1.0, help="Gewicht von --model bei --fuse")

    live.set_defaults(**(defaults or {}))

    file = sub.add_parser("file", parents=[text], help="Datei so schnell wie möglich transkribieren")
    file.add_argument("audio")
    file.add_argument("--models", default=DEFAULT_MODELS, help="mit Komma getrennt, werden fusioniert")
    file.add_argument("--threads", type=int, default=8, help="CPU-Threads für @cpu")

    for name, what in (("web", "Bedienung im Browser"), ("gui", "Bedienung im eigenen Fenster")):
        p = sub.add_parser(name, help=what)
        p.add_argument("--port", type=int, default=8765, help="Standard: 8765; 0: freien Port nehmen")
        if name == "web":
            p.add_argument("--no-browser", action="store_true", help="Browser nicht öffnen")
        p.add_argument("--glossary", metavar="DATEI")
        p.add_argument("--audience", action="store_true", help="Zuhörerseite im WLAN einschalten")
        p.add_argument("--audience-port", type=int, default=8766)
        p.add_argument("--songs", action="store_true", help="Songs einschalten")
    sub.add_parser("devices", help="Ein- und Ausgabegeräte anzeigen")
    return ap


def _glossary(path: str | None) -> Glossary:
    if not path:
        return Glossary.load(config_dir() / "glossary.json")
    if not Path(path).exists():
        raise ValueError(f"Glossar {path} gibt es nicht")
    if path.endswith(".csv"):
        return Glossary.from_csv(Path(path).read_bytes())
    return Glossary.load(path)


def _check_outputs(a) -> None:
    """Vor der Arbeit prüfen, ob die Dateien sich schreiben lassen."""
    for path in filter(None, (a.out, a.srt)):
        p = Path(path)
        if p.is_dir() or not os.access(p if p.exists() else p.parent, os.W_OK):
            raise ValueError(f"{path} lässt sich nicht schreiben. Gibt es den Ordner?")


def _write(a, text: str, lines: list[Line], langs: list[str]) -> None:
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    if a.srt:
        Path(a.srt).write_text(to_srt(lines), encoding="utf-8")
    for lang in langs:
        for target, make, suffix in ((a.out, to_text, ".txt"), (a.srt, to_srt, ".srt")):
            if target:
                p = Path(target)
                p.with_name(f"{p.stem}.{lang}{p.suffix or suffix}").write_text(make(lines, lang), encoding="utf-8")


def _profile(name: str) -> dict:
    """Profil der Bedienseite als Vorgaben für die Optionen von live."""
    known = profiles.load()
    if name not in known:
        raise ValueError(f"Profil {name!r} gibt es nicht. Vorhanden: {', '.join(known) or 'keins'}")
    p = known[name]
    out = {k: p[k] for k in ("language", "translator", "mic", "device", "project") if p.get(k) not in (None, "")}
    out["translate"] = ",".join(p.get("translate", []))
    out["speak"] = ",".join(f"{lang}={device}" if device else lang for lang, device in p.get("speak", {}).items())
    if "save" in p:
        out["save"] = ",".join(p["save"])
    return out | {"rolling": p.get("mode") == "rolling", "fast": p.get("mode") == "fast"}


class Console:
    """Ereignisse der Session als Zeilen."""

    def __init__(self):
        self.new, self.run, self.failed, self.lost = "", 0, False, 0

    def __call__(self, e) -> None:
        d = e.data
        if e.kind == "progress":
            if not d.get("download"):       # den Balken zeichnet der Download selbst
                print(d["text"], flush=True)
        elif e.kind == "state" and d["state"] == "running":
            print("Bereit. Strg+C beendet.\n", flush=True)
        elif e.kind == "final":
            self.new += " " + d["text"]
        elif e.kind == "tick":
            self.run += 1
            if self.new:
                print(f"[#{self.run:03d} {time.strftime('%H:%M:%S')}] ({d['compute_s']:.1f}s, "
                      f"Rückstand {d['lag']}) +{self.new.strip()}", flush=True)
                self.new = ""
        elif e.kind == "preview" and d["text"]:
            print(f"    Vorschau: {d['text']}", flush=True)
        elif e.kind == "translation":
            print(f"    {d['lang'].upper()}: {d['text']}", flush=True)
        elif e.kind == "backlog":           # wartenden Ton zeigt schon jede Zeile
            if d["lost_s"] > self.lost:
                print(f"    ⚠ Der Rechner kommt nicht nach: bisher {d['lost_s']:.0f} s Ton verloren", flush=True)
            self.lost = d["lost_s"]
        elif e.kind == "warning":
            print(f"    ⚠ {d['text']}", flush=True)
        elif e.kind == "error":
            self.failed = True
            print(f"Fehler: {d['text']}", file=sys.stderr, flush=True)


def _live(a, ap) -> int:
    if a.rolling and a.fast:
        ap.error("--rolling und --fast schließen sich aus")
    try:
        s = Settings(mode="rolling" if a.rolling else "fast" if a.fast else "accurate", model=a.model,
                     device=a.device, compute=a.compute, fast_device=a.fast_device, language=a.language,
                     update=a.update, context=a.context, source=a.file, mic=a.mic, speed=a.speed,
                     translate=list(parse_targets(a.translate, possible=None)), translator=a.translator,
                     speak=parse_targets(a.speak), fuse=a.fuse, weight=a.weight)
        s.validate()
        glossary = _glossary(a.glossary)
        _check_outputs(a)
        if a.file and not Path(a.file).is_file():
            raise ValueError(f"Audiodatei {a.file} gibt es nicht")
        recorder = project.Recorder(a.project, [x for x in a.save.split(",") if x],
                                    lambda text: print(f"    ⚠ {text}", flush=True)) if a.project else None
    except ValueError as e:
        ap.error(str(e))
    session, console = Session(s, glossary, ModelFactory()), Console()
    session.subscribe(console)
    if recorder:
        recorder.attach(session)
        print(f"Projekt: {recorder.folder}")
    if s.speak and not s.source:
        print("Hinweis: Kopfhörer benutzen, sonst hört das Mikrofon die Übersetzung mit.")
    session.start()
    while True:
        try:
            while not session.join(0.5):
                pass
            break
        except KeyboardInterrupt:
            print("\nBeende …", flush=True)
            if session.state == "loading":          # noch kein Text; ein Download wäre sonst nicht zu unterbrechen
                os._exit(130)
            session.stop(drain=False)
    print(f"\nFertiger Text:\n{session.text}", flush=True)
    _write(a, session.text, session.lines, s.targets)
    return int(console.failed)


def _file(a, ap) -> int:
    try:
        specs = [ModelSpec.parse(m) for m in a.models.split(",")]
        langs, glossary = list(parse_targets(a.translate, possible=None)), _glossary(a.glossary)
        mt = GlossaryTranslator(translate.create(a.translator, translate.sources(a.language), langs), glossary,
                                lambda t: print(f"⚠ {t}", file=sys.stderr)) if langs else None
        detect = langid.Detector() if langs and a.language == translate.AUTO else lambda text: a.language
        if a.language == translate.AUTO and a.models != DEFAULT_MODELS:
            raise ValueError("Die Sprache automatisch erkennen kann nur das Modell cohere")
        _check_outputs(a)
        if not Path(a.audio).is_file():
            raise ValueError(f"Audiodatei {a.audio} gibt es nicht")
    except ValueError as e:
        ap.error(str(e))
    if mt:
        mt.load()
    words = glossary.correct(transcribe(a.audio, specs, a.language, a.threads))
    splitter = SentenceSplitter()
    sentences = splitter.add(words) + splitter.flush()
    lines = [Line(s.start, s.end, s.text) for s in sentences]
    text = " ".join(w.text for w in words)
    _write(a, text, lines, [])                  # die Mitschrift ist sicher, bevor übersetzt wird
    for line, s in zip(lines, sentences):
        if mt and s.clean:
            try:
                line.translations.update(translate.into(mt, s.clean, detect(s.clean), langs))
            except Exception as e:              # ein Satz fehlt, der nächste geht weiter
                print(f"⚠ Übersetzung: {type(e).__name__}: {e}", file=sys.stderr)
    _write(a, text, lines, langs)
    if not a.out and not a.srt:
        print(text)
        for lang in langs:
            print(f"\n{lang.upper()}:\n{to_text(lines, lang)}", end="")
    return 0


def _devices() -> int:
    from livetranslate.audio import devices
    for d in devices():
        use = ", ".join(x for x, on in (("Eingang", d.inputs), ("Ausgang", d.outputs)) if on)
        star = " (Standard)" if d.default_in or d.default_out else ""
        print(f"{d.id:3}  {d.name}  [{use}]{star}")
    return 0


def _prepare_output() -> None:
    """Ohne Konsole (Fenster unter Windows) in eine Datei schreiben; Zeichen, die eine Konsole nicht kennt, ersetzen."""
    if sys.stdout is None or sys.stderr is None:
        try:
            config_dir().mkdir(parents=True, exist_ok=True)
            log = (config_dir() / "protokoll.txt").open("w", encoding="utf-8", errors="replace", buffering=1)
        except OSError:
            log = open(os.devnull, "w", encoding="utf-8")
        sys.stdout, sys.stderr = sys.stdout or log, sys.stderr or log
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def main(argv: list[str] | None = None) -> int:
    _prepare_output()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in (*COMMANDS, "-h", "--help", "--version"):
        argv.insert(0, "live")
    ap = _parser()
    a = ap.parse_args(argv)
    if getattr(a, "profile", None):
        try:
            defaults = _profile(a.profile)
        except ValueError as e:
            ap.error(str(e))
        if a.fast or a.rolling:                 # ausdrücklich gewählt
            defaults |= {"rolling": a.rolling, "fast": a.fast}
        a = _parser(defaults).parse_args(argv)
    try:
        if a.command == "live":
            return _live(a, ap)
        if a.command == "file":
            return _file(a, ap)
        if a.command == "devices":
            return _devices()
        plugins = {"audience": {"port": a.audience_port}} if a.audience else {}
        if a.songs:
            plugins["songs"] = {}
        if a.command == "web":
            from livetranslate.web import serve
            return serve(port=a.port, browser=not a.no_browser, glossary=a.glossary, plugins=plugins)
        from livetranslate.gui import run
        return run(port=a.port, glossary=a.glossary, plugins=plugins)
    except (MissingExtra, ValueError, OSError) as e:
        print(f"Fehler: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"Fehler: {e}", file=sys.stderr)
        return 1
