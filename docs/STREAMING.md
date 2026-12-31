# Streaming-STT: Konzept und Messwerte

## Problem

Das alte Verfahren transkribierte alle 3 s ein gleitendes 24-s-Fenster und fügte die überlappenden
Texte zusammen. Zwei Ursachen begrenzten die Qualität:

1. **Zusammenfügen (Pyramide):** Jeder 3-s-Slot war eine ungeordnete Wortmenge. Gleiche Wörter im
   Slot ("die … die") verschmolzen, die Reihenfolge entstand aus gemittelten, ungenauen Zeiten.
2. **Fensterschnitt:** Whisper liefert für anders geschnittene Fenster anderen Text. Selbst ein
   perfektes Zusammenfügen kann deshalb keinen Offline-Lauf reproduzieren.

Dateinamen ohne Pfad liegen in `livetranslate/asr/`.

## Verfahren (`seek_stream.py`)

faster-whisper dekodiert eine Datei schrittweise: Fenster dekodieren, vollständige Segmente
übernehmen, an deren Ende weitermachen. Live geschieht dasselbe:

- Das Fenster beginnt an der letzten Segmentgrenze (`seek`) und wächst. Alle `update` Sekunden
  entsteht daraus eine **Vorschau**, die sich ändern darf.
- Bei `context` Sekunden folgt ein Offline-Schritt. Sein Text ist **fertig** und unveränderlich,
  `seek` rückt vor. Fertiger Text überlappt nie, es gibt nichts zusammenzufügen.
- **Pegel:** faster-whisper normalisiert das Mel-Spektrum mit dem Maximum der ganzen Datei. Live
  gilt das Maximum des bisherigen Streams.
- **Nachführen:** Ein anderer Pegel verschiebt Fenstergrenzen, und jede Verschiebung wirkt auf alle
  folgenden Fenster. Steigt der Pegel in den ersten 300 s (`resync_s`), wird die Fensterkette
  nebenbei von vorn nachgerechnet, bis sie den Live-Stand einholt.
- Bei Rückstand entfallen Vorschau und Nachführen, der fertige Text hat Vorrang.

## Cohere (Standard): live = offline

Mit `--model cohere` schneidet `cohere_step.py` an der leisesten Stelle zwischen 8 und 24 s. Das
hängt nur vom Audio im Fenster ab, Pegel und Nachführen spielen keine Rolle. Live und
`livetranslate file` ergeben **bitgleichen Text** (geprüft am 31.12.2026: ganzer Vortrag, 33 min, 5365 Wörter, mit
doppeltem Tempo ohne Rückstand; mit vierfachem Tempo kam die T550 nicht nach und verwarf Ton).

Selten verfängt sich das Modell in einer Wiederholung, vor allem bei Gesang (5 von 155 Fenstern). transcribe.cpp meldet dann
einen Fehler. `CohereStep.decode` teilt das Fenster an der leisesten Stelle und liest beide Hälften; auch das hängt nur vom
Audio ab. Modellwahl: `docs/MODELLE.md`.

## Geringe Latenz: `--fast`

`fast_preview.py` lässt Cohere Nano (0,5 GB) in einem eigenen Thread laufend alles ab dem Ende des
fertigen Textes dekodieren, Takt 0,5 s. Das Hauptmodell rechnet unverändert weiter: Der fertige Text
war in allen Messungen identisch. Gemessen mit `tools/latency.py` (2 min Vortrag in Echtzeit, T550,
Rechner nebenher stark ausgelastet; zwei Läufe je Zeile):

| Wort nach dem Aussprechen | Median | 90 % innerhalb | längste Pause der Anzeige |
|---|---|---|---|
| sichtbar, Standard (3 s) | 4,1 / 5,6 s | 7,0 / 9,2 s | 5,0 s |
| sichtbar, `--fast` | 1,9 / 2,2 s | 5,4 / 5,5 s | 6,6 s |
| endgültig, beide | 20-23 s | 27-29 s | |

- Die Ausreißer entstehen, während das Hauptmodell seinen Abschnitt auf derselben GPU rechnet.
- `--update 0.25` bringt nichts mehr. VRAM zusammen 3,1 GB.
- `--fast-device igpu|cpu` lagert Nano aus. Bei hoher CPU-Last war beides viel langsamer (Median 11
  bzw. 17 s); auf ruhigem Rechner nicht gemessen.

**Früher endgültig werden** (Schnitt an der ersten Sprechpause statt nach 24 s) ist nicht eingebaut,
weil es Genauigkeit kostet:

| Schnitt | WER `fleurs_tune` | endgültig nach (Median, Vortrag) |
|---|---|---|
| Standard, 8-24 s | 3,25 % | 18,8 s |
| Pause 0,4 s, 4-12 s | 4,31 % | 5,2 s |
| Pause 0,4 s, 2-12 s | 4,39 % | 4,1 s |
| Pause 0,25 s, 2-8 s | 6,41 % | 3,0 s |

## Schnell endgültiger Text: `--rolling`

`rolling.py` dekodiert bei jedem Takt die letzten 14 s und macht Wörter endgültig, sobald sie 1 s
zurückliegen. Der Anschluss wird über die letzten 8 Wörter (Text und Zeit) gesucht.

Warum das geht (`tools/context_test.py`, Vortrag, 890 Wörter, Vergleich mit Cohere aus langen
Fenstern): Cohere braucht Vorgeschichte, aber kaum Zukunft.

| davor / danach | falsch oder fehlend |
|---|---|
| 12 s / 0 s | 6,1 % |
| 12 s / 0,5 s | 2,5 % |
| 12 s / 1 s | 2,0 % |
| 12 s / 3 s | 1,6 % |
| 4 s / 1 s | 3,7 % |
| 2 s / 1 s | 5,8 % |

| | Standard (8-24 s) | `--rolling`, 1 s Vorlauf |
|---|---|---|
| WER `fleurs_tune` (hier eingestellt) | 3,25 % | 3,51 % |
| **WER `fleurs_dev` (Gegenprobe)** | **3,08 %** | **3,48 %** |
| Abweichung vom Standard, 10 min Vortrag | - | 3,6 %, viel davon "äh"/"ähm" |
| endgültig, Median, Echtzeit auf der T550 | 20-23 s | 3,6 s (90 % in 4,6 s) |

- Ohne Rechenzeit läge der Median bei 1,5 s (Takt 1 s). Auf der T550 dauert ein Fenster 1,5-2 s,
  `--update 1` bringt dort deshalb nichts (4,0 s); auf schnellerer GPU nicht gemessen.
- Live und offline sind hier NICHT bitgleich, und das 1-%-Ziel aus AGENTS.md gilt nur für den Standard.
- Falle: Vor Pausen verschiebt Cohere die Zeit des letzten Wortes um bis zu mehrere Sekunden, und
  Zusammensetzungen wechseln die Schreibweise ("Cheops" / "Cheops-Pyramide"). Beides ergab Doppler.

## Übersetzen und Vorlesen: `--translate`, `--speak`

`speech.py` schneidet den fertigen Text in Sätze und liest Übersetzungen mit Piper vor, `translate/` übersetzt. Mit den
Standardmodellen rechnet beides auf der CPU. Zwei Sprachen auf einem Gerät kommen links und rechts.

- Ein Satz endet an `. ! ?` (nicht nach Abkürzungen), nach 2 s Pause oder nach 30 Wörtern. Füllwörter
  ("äh", "ähm") werden vor dem Übersetzen entfernt.
- Bei Rückstand spricht die Stimme 1,2- bis 1,4-mal so schnell. Es wird kein Satz ausgelassen.
- Mit `--rolling` benutzen: Im Standard ist der Text erst nach 20-23 s endgültig.
- Kopfhörer benutzen, sonst hört das Mikrofon die Übersetzung mit.
- **Glossar:** Begriffe werden vor dem Übersetzen durch Platzhalter ersetzt. Opus-MT zerstörte `⟦G0⟧` in 8 von 8 Sätzen,
  `XG0` überstand alle 8. Geht ein Platzhalter doch verloren, wird der Satz ohne Schutz übersetzt.

Modellvergleich: `docs/MODELLE.md`.

## Songs: dem Gesang folgen

`plugins/songs` hört alle 0,8 s mit Cohere Nano auf die letzten 6 s und sucht die gehörten Wörter im Liedtext
(`follower.py`). Gemessen mit `tools/eval_songs.py` auf reinem Gesang (GTSinger, je eine Solostimme, nur lokal, Lizenz
CC-BY-NC-SA). Richtig heißt: Die gesungene oder schon die nächste Zeile ist markiert.

| Song | Dauer | richtige Zeile |
|---|---|---|
| Strophen abwechselnd deutsch, englisch, spanisch | 124 s | 95 % der Zeit |
| deutsch | 72 s | 99 % |
| englisch | 109 s | 91 % |
| spanisch | 90 s | 85 % |

Die Fehler sind Verspätungen am Zeilenanfang, meist 1-3 s, einmal 8 s; falsche Sprünge gab es nicht. Ein Lauf dauert auf der T550 0,2 bis
0,4 s. Nicht gemessen: Gemeindegesang, Hall, Begleitinstrumente.

## Messwerte Whisper

Vortrag, 33 min, large-v3-turbo int8_float16, Beam 5, Update 3 s, Kontext 24 s. Referenz ist
unverändertes faster-whisper über das ganze Audio mit denselben Optionen (`chunk_length=24`).

| Verfahren | WER | verschobene Wörter |
|---|---|---|
| Pyramide (früherer Standard)¹ | 15,7 % | 121 |
| Text-Alignment (`--stitch text`)¹ | 6,3 % | 0 |
| Seek ohne Nachführen | 6,0 % | 2 |
| **Seek mit Nachführen (Standard)** | **0,5 %** | 0 |

¹ Ausgaben vom 14. November aus `bench_vortrag_out/`.

Der Wert gilt auch für das echte Programm in Echtzeit (`livetranslate --file`, 33 min mit
Vorschau): 0,50 %, kein Chunk verworfen. Auf der T550 dauert ein Takt dabei im Median 3,6 s, also
länger als das Update-Intervall; Vorschauen fallen deshalb regelmäßig aus.

Alle Abweichungen liegen vor Sekunde 250, danach ist der Text identisch. Wäre der Pegel vorab
bekannt, wären es 0,0 % (geprüft an den ersten 200 s).

**Einordnung:** Das Ziel misst Gleichheit mit dem Offline-Lauf, nicht absolute Richtigkeit.

- Gegen die übliche Datei-Transkription mit 30-s-Fenstern: live 5,6 %, offline mit 24 s ebenfalls 5,6 %.
- Gegen large-v3: live 10,9 %, offline 10,9 %.
- Schon Beam 3 statt 5 ändert den Offline-Text um 4,2 %.

## Grenzen

- Fertiger Text kommt im Median 14 s nach dem Wort, höchstens etwa 27 s. Schneller ist nur die Vorschau.
- Liegt die lauteste Stelle nach `resync_s`, wird nicht mehr nachgeführt. Dann ist wieder mit rund
  6 % Abweichung vom Offline-Lauf zu rechnen; schlechter als offline ist der Text dadurch kaum
  (gegen large-v3 11,6 % statt 10,9 %).
- Der Vergleich gilt nur für bitgleiches Audio. Schon die Umwandlung von Float nach 16 Bit
  (Abweichung 0,000015 pro Sample) verschiebt Fenstergrenzen und ändert einzelne Wörter.
- Gemessen an einer einzigen Aufnahme.

## Wechselnde Sprachen: `--language auto`

- Das Modell bekommt keine Sprache vorgegeben. Auf rein deutschem Text ändert das nichts: 3,25 % WER auf `fleurs_tune`, wie mit `de`.
- Falle: Wechselt die Sprache in einem Fenster, überspringt Cohere manchmal einen ganzen Satz, auch mit fester Sprache. Die
  Wortzeiten zeigen dann eine Lücke, obwohl gesprochen wird. `CohereStep._reread` liest solche Stellen (ab 0,8 s) einzeln, nur bei `auto`.
- Gemessen an sechs künstlich gesprochenen Mischungen (Piper, je 9 Sätze in de, en, es):

| | WER schnell endgültig | WER am genauesten | fehlende Sätze |
|---|---|---|---|
| ohne Nachlesen (3 Mischungen) | 12,7 % | 27,0 % | 3 und 7 von 27 |
| mit Nachlesen (dieselben) | 1,2 % | 2,0 % | 0 und 1 von 27 |
| mit Nachlesen (die 3 anderen, Gegenprobe) | 1,1 % | 0,0 % | 0 von 27 |

- Preis auf 5 min deutschem Vortrag gegen `de`: 2 bis 4 Einschübe, darunter "um yeah" aus Verlegenheitslauten, aber auch zwei
  deutsche Wortgruppen, die mit `de` fehlen (nicht am Ton nachgehört).
- Echte Sprecher mit Akzent und mehrere Sprachen innerhalb eines Satzes sind nicht gemessen.
- Die Sprache eines Satzes bestimmt `livetranslate/langid.py` am Text: auf FLEURS (`tune`) 99,3 % richtig bei fünf Wörtern, 90,5 % bei zwei.
  Unter 0,9 Sicherheit gilt die Sprache davor.
