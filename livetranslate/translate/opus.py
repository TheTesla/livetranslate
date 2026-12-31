"""Opus-MT (Helsinki-NLP, Apache-2.0): ein kleines Modell je Sprachpaar, schnell auf der CPU."""
from __future__ import annotations

from livetranslate.extras import MissingExtra

# Fertig für CTranslate2 umgewandelte Modelle mit fester Fassung: (Quelle, Ziel) -> Revision
MODELS = {
    ("de", "en"): "7134d80efb6dbc284567cbeb55a517dc2974f722",
    ("de", "es"): "b0006f3f04f41df6a909467de2adee0166fce6ae",
    ("de", "fr"): "33c6adcef9fe2fd35a3bee80f70cae6244c81f23",
    ("de", "it"): "6ade7f09833c05299933369dcf651df384c8aace",
    ("en", "de"): "3998844c0d44ff2aa5aaf5a1cf8365b6eb4fd783",
    ("es", "de"): "419a2bec7d073012c2995df06164dfca1c848054",
    ("es", "en"): "ef459fb7b0511ea2d1ec9279f8d6cf80661bf9f7",
    ("fr", "de"): "63a4562963e49570d0d307dc22f3321d1ddb27c2",
    ("fr", "en"): "b88efd065a8720e0beeaba2efd53b1dc9a29cfc0",
}


class _Pair:
    def __init__(self, source: str, target: str):
        from livetranslate.asr.cuda import preload
        preload()
        try:
            import ctranslate2
            import sentencepiece
        except ImportError:
            raise MissingExtra("Die Übersetzung", "translate") from None
        from huggingface_hub import snapshot_download
        path = snapshot_download(f"gaudi/opus-mt-{source}-{target}-ctranslate2", revision=MODELS[source, target],
                                 allow_patterns=["*.json", "*.bin", "*.spm"])
        self._model = ctranslate2.Translator(path, device="cpu", compute_type="int8", intra_threads=4)
        self._source = sentencepiece.SentencePieceProcessor(f"{path}/source.spm")
        self._target = sentencepiece.SentencePieceProcessor(f"{path}/target.spm")

    def __call__(self, text: str) -> str:
        tokens = self._source.encode(text, out_type=str) + ["</s>"]
        result = self._model.translate_batch([tokens], beam_size=4, max_decoding_length=256)
        return self._target.decode(result[0].hypotheses[0]).strip()


class OpusMt:
    placeholder = "XG{}"        # überstand 8 von 8 Sätzen in en und es, ⟦G0⟧ keinen einzigen

    @staticmethod
    def targets(source: str) -> list[str]:
        return [t for s, t in MODELS if s == source]

    def __init__(self, source: str, targets: list[str]):
        self.source, self._targets, self._models = source, targets, {}

    def load(self) -> None:
        for t in self._targets:
            if t not in self._models:
                self._models[t] = _Pair(self.source, t)

    def translate(self, text: str, targets: list[str]) -> list[str]:
        if not text.strip():
            return [""] * len(targets)
        self.load()
        return [self._models[t](text.strip()) for t in targets]
