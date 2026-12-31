"""Verständliche Meldung, wenn ein Zusatz nicht installiert ist."""


class MissingExtra(RuntimeError):
    def __init__(self, what: str, extra: str):
        super().__init__(f'{what} fehlt. Installieren mit: pip install "livetranslate[{extra}]"')
