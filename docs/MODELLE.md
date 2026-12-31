# Modellvergleich (Dezember 2026)

Geprüfter Text: FLEURS Deutsch (`tools/make_fleurs.py`), vorgelesene Sätze.
`tune` diente zum Einstellen, `test` und `holdout` nur zum Messen. WER roh, ohne Satzzeichen
und Groß-/Kleinschreibung.

| Modell | tune (12 min) | test (12 min) | **holdout (56 min)** | Tempo auf T550 | Bewertung |
|---|---|---|---|---|---|
| **Cohere Transcribe 2** (Q8) | 3,25 % | 1,92 % | **2,79 %** | 9× Echtzeit | **Standard.** Am genauesten und schnell |
| Qwen3-ASR 1.7B (Q8) | 4,31 % | – | 4,16 % | 3–4× | gut, aber keine Wortzeiten |
| Canary 1B v2 (int8) | 4,75 % | 3,39 % | 5,05 % | nur CPU getestet | unauffällig |
| Parakeet TDT v3 (int8) | 4,57 % | 4,12 % | 5,79 % | CPU: 9× | gut für Rechner ohne GPU |
| Whisper large-v3-turbo | 4,75 % | 3,57 % | – | 7× | bestes Whisper-Modell für live |
| Whisper large-v3 | 5,80 % | 3,39 % | – | 2,4× | halluziniert bei freier Rede (Schleifen) |
| Whisper medium | 6,68 % | 4,58 % | – | CPU: 1,5× | überholt |

Die kleinen Hälften streuen stark (1 Wort = 0,09 Punkte). Maßgeblich ist `holdout`.

## Abweichung untereinander

`tools/compare_models.py fleurs_tune fleurs_test vortrag_16k` gibt die vollständigen Matrizen aus.
Auf vorgelesenem Text weichen die Modelle 2–7 % voneinander ab, beim Vortrag (freie Rede) 7–11 %.
Cohere schreibt dort Fülllaute („ähm") mit; ein Teil des Abstands kommt daher.

## Lohnt sich Fusion?

- Whisper-Modelle untereinander: ja. turbo + large-v3 + medium: 2,75 % statt 3,39 % (test).
- Mit Cohere: nein. Cohere + Qwen 2,77 % statt 2,79 % (holdout), mit mehr Modellen schlechter (3,2–3,3 %).

Deshalb ist Cohere allein Standard. Fusion bleibt über `--fuse` bzw. `--models` möglich.

## Warum nicht unter 1 %?

Aufteilung der 2,79 % auf holdout (`tools/oracle.py`, Cohere + Qwen + Parakeet + Canary):

| Anteil | |
|---|---|
| 0,68 % | nur Schreibweise („Webseite"/„Website" zählt nicht dazu, „km"/„Kilometer" schon) |
| 0,59 % | alle vier Modelle widersprechen einstimmig der Referenz; geprüft, siehe unten |
| 0,48 % | ein anderes Modell hat es richtig |
| 1,04 % | kein Modell hat es richtig, meist fremde Eigennamen |

Selbst eine perfekte Auswahl unter den vier Modellen käme roh auf 2,3 %, ohne Schreibweise und
strittige Stellen auf 1,04 %. Voxtral Small 24B wurde nachträglich getestet, siehe unten.

### Prüfung der strittigen Stellen (`tools/verify_disputed.py`)

FLEURS enthält viele Sätze von mehreren Sprechern. An den 32 strittigen Wörtern gilt:

- **16 Wörter:** Bei einem anderen Sprecher versteht Cohere genau den Referenztext. Das Modell kann das
  Wort also; in der gemessenen Aufnahme wurde sehr wahrscheinlich anders gelesen.
- **14 Wörter:** Keine Aufnahme ergibt den Referenztext. Darunter Tippfehler der Referenz
  ("Schlafunterbrechnung"), ein "x" ohne hörbare Entsprechung und Schreibweisen ("Webseite"/"Website"),
  aber möglicherweise auch gemeinsame Modellfehler ("Stätte"/"Städte").
- **2 Wörter:** nur eine Aufnahme vorhanden, nicht prüfbar.

Schreibweise und strittige Stellen zusammen ergeben 1,27 %. Eine rohe WER unter 1 % verlangt auf diesem
Datensatz also, auch Lesefehler und Schreibeigenheiten der Referenz zu treffen.

Cohere Transcribe 2 unterstützt in transcribe.cpp 0.6 **keine** Vokabularliste (Parameter wird ignoriert).

## Nachtrag 23.12.2026: weitere Modelle und Einstellungen (nur `fleurs_tune`)

| Versuch | WER | Anmerkung |
|---|---|---|
| Voxtral Small 24B (Q4_K_M) | 3,16 % | rund 9× langsamer als Echtzeit auf der CPU, 14 GB RAM; nur offline |
| GigaAM Multilingual v2 (Q8) | 4,66 % | schnell, in der Fusion mit Cohere kein Gewinn |
| Cohere F16 statt Q8 | 3,25 % | gleich viele Fehler, Q8 genügt |
| Cohere, Abschnitte 30 s / 16 s | 3,16 / 3,08 % | 1-2 Wörter Unterschied, Rauschen |
| Cohere mit `itn` oder `prompt` | 3,25 % | wird vom Modell ignoriert |
| Cohere, Stil `clean` | – | mehr echte Fehler (2,11 % statt 1,32 %) |
| **Fusion Voxtral + Qwen + Parakeet** (Gewichte 2, 2, 1) | **2,28 %** | bester von 455 Versuchen, daher zu optimistisch |

### Gegenprobe auf `holdout`: Gewinn nicht bestätigt

Kombination und Gewichte standen vor der Messung fest (56 min, 5408 Wörter):

| | tune | **holdout** |
|---|---|---|
| **Cohere allein** | 3,25 % | **2,79 %** |
| Voxtral Small allein | 3,16 % | 3,22 % |
| Fusion Voxtral + Qwen + Parakeet | 2,28 % | 3,24 % |

Die 2,28 % waren Überanpassung: der beste von 455 Versuchen auf nur 1138 Wörtern. Cohere allein
bleibt Standard, live und offline. `holdout` ist damit verbraucht; für neue Vergleiche frische Sätze
nehmen (FLEURS `dev`).

### Nachkorrektur durch ein Sprachmodell: nicht bestätigt

Gemma 3 12B (Q4_K_M, lokal über Ollama) bekam den Cohere-Text und sollte Hörfehler korrigieren,
wahlweise mit den Transkripten von Qwen, Parakeet und Canary als Alternativen.

| | tune (12 min) | **frisch: `fleurs_dev` (25 min, 2499 Wörter)** |
|---|---|---|
| **Cohere allein** | 3,25 % | **3,08 %** |
| + Gemma, nur Cohere-Text | 3,16 % | nicht gemessen |
| + Gemma, mit Alternativen | 2,72 % | 3,16 % |

Unterschied auf frischem Text: +0,08 Punkte (95-%-Bereich -0,36 bis +0,52), also kein Gewinn.
Gemma verbessert Namen ("Casabranca" -> "Casablanca"), ersetzt aber auch Richtiges ("Auckland" ->
"Oakland", "hebräischen" -> "jüdischen"). Ein größeres Sprachmodell ist nicht getestet.
`fleurs_dev` ist damit für die Nachkorrektur verbraucht (`tools/make_fleurs_dev.py`).

## Übersetzung (31.12.2026)

Deutsch nach Englisch und Spanisch, 80 Sätze aus FLEURS `tune` (chrF, höher ist besser, `tools/eval_translate.py`) und 24 Sätze
freie Rede aus einem Vortrag, von Hand gelesen.

| Modell | en | es | je Satz, beide Sprachen | Lizenz | Befund |
|---|---|---|---|---|---|
| **Opus-MT** (Standard) | **68,1** | **50,3** | 0,7 s, CPU | Apache-2.0 | erfindet nichts, freie Rede manchmal holprig |
| Hy-MT3 1.8B (Q4) | 67,7 | 51,8 | 3,1 s, T550 heiß | Apache-2.0 | beste freie Rede, 2 missglückte Sätze |
| SalamandraTA 2B (Q4) | 67,4 | 50,2 | nicht verwertbar | Apache-2.0 | "über 50 Grad" wurde "over 100 degrees" |
| LMT-60 1.7B (Q4) | 66,5 | 48,9 | nicht verwertbar | Apache-2.0 | schwächer als Opus-MT |
| NLLB-200 600M | 65,8 | 50,3 | 3,0 s, CPU | **CC-BY-NC** | erfindet ganze Sätze ("The Commission has already taken …") |

Weitere Richtungen (je 50 Sätze aus `tune`, nur chrF): en→es 57,3, en→fr 70,2, en→it 58,1, es→fr 59,0,
es→it 53,6, fr→es 53,2. Werte verschiedener Zielsprachen sind nicht vergleichbar. fr→it läuft ungemessen über Englisch, weil es kein
fertiges Modell gibt.

Hy-MT3 läuft über Ollama auf der Grafikkarte neben der Erkennung. Es belegt 1,7 GB Grafikspeicher und passt damit nicht
neben Cohere auf eine Karte mit 4 GB; auf der T550 wäre es für zwei Sprachen auch zu langsam. Mit 8 GB die bessere Wahl:
`--translator hy-mt3` (die 8 GB sind gerechnet, nicht ausprobiert). Nicht gemessen: Hy-MT3 7B, MADLAD-400. HY-MT1.5 ist in der EU
nicht lizenziert.
