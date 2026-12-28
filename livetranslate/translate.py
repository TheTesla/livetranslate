"""NLLB translation via CTranslate2 with glossary protect-and-substitute."""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Dict, List, Optional

log = logging.getLogger(__name__)


class Glossary:
    """Source-term -> per-target-language term, applied via placeholders."""

    def __init__(self, mapping: Optional[Dict[str, Dict[str, str]]] = None):
        # longest first so multi-word terms win over their prefixes
        terms = sorted((mapping or {}).items(), key=lambda kv: -len(kv[0]))
        self.terms: List[str] = [t for t, _ in terms]
        self.mapping: Dict[str, Dict[str, str]] = mapping or {}
        self._patterns = {
            t: re.compile(r"(?<![\w])" + re.escape(t) + r"(?![\w])", re.IGNORECASE)
            for t in self.terms
        }

    @classmethod
    def from_file(cls, path: str) -> "Glossary":
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return cls(data.get("glossary", data))
        except FileNotFoundError:
            return cls({})

    def protect(self, text: str) -> tuple[str, Dict[str, str]]:
        """Replace glossary terms with placeholders. Returns (text, restore_map)."""
        restore: Dict[str, str] = {}
        for i, term in enumerate(self.terms):
            if term.lower() not in text.lower():
                continue
            ph = f"⟦G{i}⟧"
            new_text, n = self._patterns[term].subn(ph, text)
            if n:
                restore[ph] = term
                text = new_text
        return text, restore

    def restore(self, text: str, restore_map: Dict[str, str], target: str) -> str:
        for ph, src_term in restore_map.items():
            repl = self.mapping.get(src_term, {}).get(target, src_term)
            text = text.replace(ph, repl)
        return text


class NllbTranslator:
    """Lazy-loaded NLLB-200 (CTranslate2 int8) translator.

    One model serves all target languages: the target is passed per call as
    the decoder prefix token (forced_bos equivalent).
    """

    def __init__(
        self,
        model_repo: str = "entai2965/nllb-200-distilled-600M-ctranslate2",
        compute_type: str = "int8",
        device: str = "auto",
        beam_size: int = 1,
        max_new_tokens: int = 256,
    ):
        self.model_repo = model_repo
        self.compute_type = compute_type
        self.device = device
        self.beam_size = beam_size
        self.max_new_tokens = max_new_tokens
        self._translator = None
        self._tokenizer = None
        self._load_lock = threading.Lock()
        self.glossary = Glossary({})

    def load(self) -> None:
        if self._translator is not None:
            return
        with self._load_lock:               # finalizer + translator threads race here
            if self._translator is not None:
                return
            import ctranslate2
            from huggingface_hub import snapshot_download
            from transformers import AutoTokenizer

            path = snapshot_download(self.model_repo)
            self._translator = ctranslate2.Translator(
                path, device=self.device, compute_type=self.compute_type
            )
            # tokenizer comes from the original HF model (small download, weights only cache)
            self._tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
            log.info("NLLB translator ready (%s, %s/%s)", self.model_repo, self.device, self.compute_type)

    @property
    def loaded(self) -> bool:
        return self._translator is not None

    def translate(self, text: str, source: str, target: str) -> str:
        """Translate text; source/target are FLORES-200 codes (e.g. deu_Latn)."""
        return self.translate_all(text, source, [target])[0]

    def translate_all(self, text: str, source: str, targets: List[str]) -> List[str]:
        """Same text into several languages in one batch."""
        text = text.strip()
        if not text:
            return [""] * len(targets)
        self.load()
        protected, restore_map = self.glossary.protect(text)
        # encode(..., src_lang=...) is silently ignored and marks the text as English.
        self._tokenizer.src_lang = source
        src_tokens = self._tokenizer.convert_ids_to_tokens(self._tokenizer.encode(protected))
        results = self._translator.translate_batch(
            [src_tokens] * len(targets),
            target_prefix=[[t] for t in targets],
            beam_size=self.beam_size,
            max_decoding_length=self.max_new_tokens,
        )
        out = []
        for target, result in zip(targets, results):
            tokens = result.hypotheses[0][1:]  # drop the target language token
            line = self._tokenizer.decode(
                self._tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True)
            out.append(self.glossary.restore(line, restore_map, target).strip())
        return out


def load_glossary_into(translator: NllbTranslator, path: str) -> None:
    translator.glossary = Glossary.from_file(path)
