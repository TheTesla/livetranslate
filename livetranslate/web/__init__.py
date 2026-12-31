"""Bedienseite im Browser."""
from livetranslate.extras import MissingExtra


def serve(**options) -> int:
    try:
        from livetranslate.web.server import serve
    except ImportError:
        raise MissingExtra("Die Weboberfläche", "web") from None
    return serve(**options)
