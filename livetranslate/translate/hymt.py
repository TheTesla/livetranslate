"""Hy-MT3 1.8B (Tencent, Apache-2.0) über ein lokales Ollama: genauer als Opus-MT, braucht mehr Rechenzeit."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

MODEL = "hf.co/tencent/Hy-MT3-1.8B-GGUF:Q4_K_M"
NAMES = {"de": "German", "en": "English", "es": "Spanish", "fr": "French", "it": "Italian"}
PROMPT = ("<｜hy_begin▁of▁sentence｜><｜hy_User｜>Translate the following text into {lang}. Note that you should only "
          "output the translated result without any additional explanation:\n\n{text}<｜hy_Assistant｜>")


class HyMt:
    placeholder = "XG{}"

    @staticmethod
    def targets(source: str) -> list[str]:
        return [t for t in NAMES if t != source] if source in NAMES else []

    def __init__(self, sources: list[str], targets: list[str]):
        host = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
        self.url = host if host.startswith("http") else f"http://{host}"
        self.ready = False

    def _post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as r:
            return json.load(r)

    def load(self) -> None:
        if self.ready:
            return
        try:
            self._post("/api/show", {"model": MODEL})
        except urllib.error.HTTPError:
            raise RuntimeError(f"Hy-MT3 fehlt. Einmal laden mit: ollama pull {MODEL}") from None
        except OSError:
            raise RuntimeError(f"Ollama ist unter {self.url} nicht erreichbar (https://ollama.com)") from None
        self.ready = True

    def translate(self, text: str, source: str, targets: list[str]) -> list[str]:
        if not text.strip():
            return [""] * len(targets)
        return [self._post("/api/generate", {
            "model": MODEL, "raw": True, "stream": False, "keep_alive": "30m",
            "prompt": PROMPT.format(lang=NAMES[t], text=text.strip()),
            "options": {"temperature": 0, "num_predict": 256, "num_ctx": 1024,
                        "stop": ["<｜hy_place▁holder▁no▁2｜>"]},
        })["response"].strip() for t in targets]
