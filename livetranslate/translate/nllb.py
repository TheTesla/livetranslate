"""NLLB-200 600M. Achtung: CC-BY-NC, also nicht kommerziell nutzbar, und erfindet manchmal ganze Sätze."""
from __future__ import annotations

from livetranslate import download
from livetranslate.extras import MissingExtra

CODES = {"de": "deu_Latn", "en": "eng_Latn", "es": "spa_Latn", "fr": "fra_Latn", "it": "ita_Latn"}


class NllbTranslator:
    placeholder = "XG{}"

    @staticmethod
    def targets(source: str) -> list[str]:
        return [t for t in CODES if t != source] if source in CODES else []

    def __init__(self, source: str, targets: list[str], device: str = "cpu", compute_type: str = "int8",
                 beam_size: int = 1):
        self.source, self.device, self.compute_type, self.beam_size = source, device, compute_type, beam_size
        self._translator = self._tokenizer = None

    def load(self) -> None:
        if self._translator is not None:
            return
        from livetranslate.asr.cuda import preload
        preload()
        try:
            import ctranslate2
            from transformers import AutoTokenizer
        except ImportError:
            raise MissingExtra("NLLB", "nllb") from None
        print("Hinweis: NLLB darf nur nichtkommerziell benutzt werden (CC-BY-NC-4.0).")
        path = download.folder("entai2965/nllb-200-distilled-600M-ctranslate2",
                               "86876131d0a16b17ced0a5c558fdc3e4613ae545", ["*"])
        self._tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
        self._translator = ctranslate2.Translator(path, device=self.device, compute_type=self.compute_type)

    def translate(self, text: str, targets: list[str]) -> list[str]:
        if not text.strip():
            return [""] * len(targets)
        self.load()
        tok = self._tokenizer
        tok.src_lang = CODES[self.source]       # encode(..., src_lang=...) wird stillschweigend ignoriert
        tokens = tok.convert_ids_to_tokens(tok.encode(text.strip()))
        results = self._translator.translate_batch(
            [tokens] * len(targets), target_prefix=[[CODES[t]] for t in targets],
            beam_size=self.beam_size, max_decoding_length=256)
        return [tok.decode(tok.convert_tokens_to_ids(r.hypotheses[0][1:]), skip_special_tokens=True)
                .strip().removeprefix("- ") for r in results]
