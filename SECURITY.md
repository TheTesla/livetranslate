# Sicherheit

Schwachstellen bitte nicht öffentlich melden, sondern über „Report a vulnerability“ im Reiter „Security“ des Repositorys.

Was das Programm voraussetzt und wogegen es sich schützt:

- **Bedienseite:** nur auf `127.0.0.1`. Anfragen fremder Webseiten im selben Browser werden abgewiesen (Prüfung von `Host` und
  `Origin`). Wer am selben Rechner angemeldet ist, kann sie bedienen. Sie gehört nicht hinter einen Reverse Proxy ins Netz.
- **Zuhörerseite:** eigener Server, aus, solange man sie nicht einschaltet. Jeder im selben Netz kann den Text lesen und den Ton
  hören, ohne Passwort und unverschlüsselt. Er kann nichts bedienen und keine Dateien lesen.
- **Mitschriften** sichert die Bedienseite im Klartext unter `~/.local/share/livetranslate/mitschriften`, bis man sie löscht. Einen
  anderen Ort legt die Umgebungsvariable `LIVETRANSLATE_DATA` fest.
- **Plugins** aus fremden Paketen laufen mit allen Rechten des Programms. Nur installieren, was man auch sonst ausführen würde.
- **Modelle** werden von Hugging Face in fest eingetragenen Fassungen geladen, Stimmen vom Piper-Projekt.
