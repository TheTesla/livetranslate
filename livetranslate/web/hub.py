"""Ereignisse nummerieren, aufheben und an Browser verteilen, ohne auf langsame zu warten."""
from __future__ import annotations

import threading
from collections import deque


class Client:
    def __init__(self, deliver, close):
        self.deliver, self.close, self.waiting = deliver, close, 0

    def sent(self) -> None:
        """Der Empfänger hat ein Ereignis abgenommen."""
        self.waiting -= 1


class Hub:
    """publish() vergibt fortlaufende Nummern; wer die Verbindung verliert, holt ab der letzten Nummer nach."""

    def __init__(self, limit: int = 5000, backlog: int = 1000):
        self.backlog, self.last = backlog, 0
        self.lock = threading.RLock()
        self.clients: list[Client] = []
        self._kept: deque = deque(maxlen=limit)

    def publish(self, kind: str, data: dict) -> dict:
        with self.lock:
            self.last += 1
            item = {"id": self.last, "kind": kind, "data": data}
            self._kept.append(item)
            for c in list(self.clients):
                if c.waiting >= self.backlog:       # schläft oder ist zu langsam: verbindet sich neu
                    self.clients.remove(c)
                    c.close()
                else:
                    c.waiting += 1
                    c.deliver(item)
            return item

    def since(self, after: int) -> list[dict] | None:
        """Ereignisse nach Nummer `after`; None: so alte gibt es nicht mehr, Zustand neu laden."""
        with self.lock:
            first = self._kept[0]["id"] if self._kept else self.last + 1
            if after > self.last or after + 1 < first:
                return None
            return [x for x in self._kept if x["id"] > after]

    def connect(self, deliver, close) -> Client:
        with self.lock:
            client = Client(deliver, close)
            self.clients.append(client)
            return client

    def disconnect(self, client: Client) -> None:
        with self.lock:
            if client in self.clients:
                self.clients.remove(client)
