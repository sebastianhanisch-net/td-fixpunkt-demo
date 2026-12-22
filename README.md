# Wohin TD läuft – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-td-fixpunkt-demo.streamlit.app/)**

Teil der „Konzepte“-Reihe zur Funktionsapproximation für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Vorausgesetzt wird die Idee aus „Merkmale statt Tabelle“ (dort lernt der Lerner aus den Ausgängen ganzer Fahrten); neu ist hier, dass er aus der **nächsten Schätzung** lernt (TD, Bootstrapping). Die Demo „Drei Zutaten: wenn Werte davonlaufen“ fragt, was passiert, wenn die Gewichtung nicht zur Politik passt; „Gierig ins Abseits“ fragt, was beim Verbessern der Politik passiert.

Das Beispiel: ein **Gang mit 1 000 Fächern**. Ein Roboter springt um 1 bis J Fächer nach links oder rechts (je gleich wahrscheinlich), bis er den Gang verlässt (links: Belohnung -1, rechts: +1), Start im Fach 500, ohne Diskontierung. Der Wert eines Fachs ist der erwartete Ausgang von dort aus. Statt 1 000 Zahlen lernt der Lerner ein Gewicht je Fächergruppe.

## Warum dieses Problem

Wer Werte mit wenigen Gewichten darstellt, hofft, dass das Lernverfahren die bestmögliche Darstellung findet. TD tut das im Allgemeinen nicht: Es lernt gegen seine eigenen Schätzungen und landet dann an einem anderen Punkt, dem **TD-Fixpunkt** (bei einer Tabelle mit einem Gewicht je Fach fallen beide zusammen). Die Kernfrage: **Wie weit liegt der Fixpunkt von der besten Darstellung entfernt, und holt TD diesen Nachteil durch schnelleres Lernen auf?**

## Modell

Die Merkmale sind gleich große Gruppen von Fächern (5, 10, 20, 50 oder 100 Gruppen): die Schätzung eines Fachs ist das Gewicht seiner Gruppe. Gewichtet wird mit der Verteilung d der Aktualisierungen (wie oft welches Fach zum Lernen kommt). Der Fehler ist die Wurzel des mit d gewichteten mittleren quadratischen Abstands zum wahren Wert. Die beste Darstellung ist die gewichtete Projektion, der TD-Fixpunkt löst A w = b mit A = Φ'D(I - P)Φ und b = Φ'Dr. Die Formeln stehen im Expander „📐 Mathematische Formulierung“ der App.

## Methodik

- **Exakt (live):** wahrer Wert, beste Darstellung und TD-Fixpunkt aus linearen Gleichungen; wählbar sind Gruppenzahl, Sprungweite (10, 100, 400) und Gewichtung (Besuche ab Fach 500, alle Fächer gleich, Besuche ab Fach 100).
- **LSTD gegen kleinste Quadrate (vorgerechnet):** LSTD rechnet den Fixpunkt aus den beobachteten Übergängen, die kleinsten Quadrate (Monte Carlo) die beste Darstellung aus den Ausgängen, **auf denselben Fahrten**. Feste Ridge λ = 0,1 für beide, 100 Läufe (Zufalls-Seed 2202), 1 bis 10 000 Episoden, nur Sprungweite 100. „Klar vorn“ heißt: gepaarter Unterschied größer als zwei Standardfehler, sonst „offen“.
- **Semi-Gradient-TD gegen Gradient-MC (vorgerechnet):** Schrittweite entweder konstant (beste von 16 Werten 2⁻¹⁵ bis 1, je Gruppenzahl, Datenmenge und Verfahren auf 20 eigenen Läufen mit Zufalls-Seed 1101 gewählt, gemessen auf 100 Läufen mit Zufalls-Seed 2202) oder fallend (1 / Besuche der Gruppe). Startwert aller Gewichte 0 oder 0,5.
- Die Messung entsteht mit `python tools/erzeuge_messung.py` und steht in `tdf_messung.json`; `--check` rechnet sie neu und vergleicht.

## Befunde (gemessen, keine Behauptungen)

### Der Fixpunkt ist nicht die beste Darstellung (exakt, Sprungweite 100, Besuche ab Fach 500)

| Gruppen | beste Darstellung | TD-Fixpunkt | Faktor |
|---:|---:|---:|---:|
| 5 | 0,1049 | 0,2335 | 2,22 |
| 10 | 0,0544 | 0,1167 | 2,15 |
| 20 | 0,0273 | 0,0482 | 1,77 |
| 50 | 0,0109 | 0,0155 | 1,42 |
| 100 | 0,0054 | 0,0067 | 1,24 |

Faktoren über der besten Darstellung je Sprungweite, Sprungweite und Gewichtung wie angegeben, Gruppen 5 / 10 / 20 / 50 / 100:

| Bedingung | Faktoren |
|---|---|
| Sprungweite 10, Besuche ab Fach 500 | 3,5 / 6,4 / 11,3 / 18,9 / 14,9 |
| Sprungweite 400, Besuche ab Fach 500 (Gegenfall) | 1,02 / 1,19 / 1,09 / 1,02 / 1,01 |
| Sprungweite 100, alle Fächer gleich | 1,15 / 1,06 / 1,02 / 1,00 / 1,00 |
| Sprungweite 100, Besuche ab Fach 100 | 3,57 / 2,43 / 1,60 / 1,18 / 1,08 |

- Bei Sprungweite 100 und Besuchsgewichtung fällt der Faktor mit feineren Gruppen; bei Sprungweite 10 und 400 ist das nicht so.
- Mit **Fourier**- (Ordnung 1, 3, 5, 10, 20) oder **Polynommerkmalen** (Ordnung 1, 3, 5) und Besuchsgewichtung ab Fach 500 liegt der Faktor bei Sprungweite 100 zwischen 1,00 und 1,03, bei Sprungweite 10 bis 1,14, bei Sprungweite 400 bis 1,01. Bei anderer Gewichtung reicht er über alle drei Sprungweiten bis 3,6.

### Holt Tempo den Nachteil auf? (Sprungweite 100, LSTD gegen kleinste Quadrate, λ = 0,1, 100 Läufe)

Gemessene Datenmengen: 1, 3, 10, 30, 100, 300, 1 000, 3 000 und 10 000 Episoden.

| Gruppen | LSTD klar vorn | offen | Monte Carlo klar vorn |
|---:|---|---|---|
| 5 | bis 10 | – | ab 30 |
| 10 | bis 30 | 100 | ab 300 |
| 20 | bis 300 | 1 000 | ab 3 000 |
| 50 | bis 3 000 | 10 000 | nirgends |
| 100 | bei allen gemessenen | – | nirgends |

- **Je gröber die Gruppen, desto früher ist Monte Carlo besser** (bei Sprungweite 100). Bei 5 Gruppen und 10 000 Episoden liegt LSTD bei 0,234 (nahe am Fixpunkt 0,2335) und Monte Carlo bei 0,106 (nahe an der besten Darstellung 0,1049).
- Die Zellen am Übergang können sich mit einem anderen Zufalls-Seed um eine Stufe verschieben (Messung dieser README auf fünf weiteren Zufalls-Seeds, nicht im Test).
- Im gemessenen Lauf (Zufalls-Seed 2202) ist die Einordnung „klar vorn / offen“ bei λ = 0,01, 0,1 und 1 in jeder Zelle dieselbe; mit anderen Zufalls-Seeds weichen einzelne Zellen ab (Messung dieser README, nicht im Test). Das **Niveau** bei wenig Daten hängt aber an λ: 5 Gruppen, 1 Episode: 0,888 / 0,683 / 0,351 (λ = 0,01 / 0,1 / 1).
- Ohne Ridge ist die Gleichung von LSTD nach 1 Episode in 74 bis 100 % der Läufe singulär (je nach Gruppenzahl). Mit λ = 0,1 ist LSTD dann lösbar, aber bei 5 Gruppen in allen Läufen schlechter als der Startwert 0 (Fehler 0,405), bei 100 Gruppen in 5 %.

### Mit Schrittweite statt LSTD (Sprungweite 100, 100 Läufe, 1 bis 3 000 Episoden)

- **Konstante Schrittweite, Startwert 0:** Gradient-MC ist klar vorn bei 5 Gruppen ab 300 Episoden, bei 10 Gruppen bei 3 000, bei 20 und 50 Gruppen nirgends, bei 100 Gruppen nur bei wenig Daten und nur knapp: im gemessenen Lauf (Zufalls-Seed 2202) bei 3, 10 und 30 Episoden (Abstand höchstens 0,013); ab 100 Episoden liegt dort TD klar vorn. Welche Datenmengen bis 30 Episoden klar sind, hängt am Zufalls-Seed; auf fünf weiteren Zufalls-Seeds bleibt der Vorsprung von Gradient-MC bei höchstens rund 0,02, und TD liegt ab 100 Episoden ebenfalls klar vorn (Messung dieser README, nicht im Test).
- **Konstante Schrittweite, Startwert 0,5 (die Falle):** Ab 10 Gruppen liegt Gradient-MC bei wenig Daten vorn: bei 10 Gruppen bei 1 und 3, bei 20 bis 10, bei 50 bis 30, bei 100 bis 100 Episoden. Bei 100 Gruppen und 30 Episoden: TD 0,562 gegen Gradient-MC 0,335 (mit Startwert 0: 0,311 gegen 0,300, ein kleiner Abstand, dessen Vorzeichen vom Zufalls-Seed abhängt). TD übernimmt den falschen Startwert in seine Ziele; Gradient-MC lernt aus den Ausgängen.
- **Fallende Schrittweite 1 / Besuche:** Gradient-MC (dann der Mittelwert der Ausgänge) liegt bei allen fünf Gruppenzahlen ab 30 Episoden klar vorn (Startwert 0), bei Startwert 0,5 ab 10. TD nähert sich mit dieser Regel dem Fixpunkt sehr langsam: 5 Gruppen, 3 000 Episoden: 0,293 gegen 0,108 (Fixpunkt: 0,234).

## Befunde und Korrekturen

- Mit der Ridge λ = 1 war LSTD bei feinen Gruppen deutlich verzerrt (100 Gruppen, 100 Episoden: 0,127 statt 0,079 bei λ = 0,1); festgelegt wurde deshalb λ = 0,1.
- „Mit Fourier- oder Polynommerkmalen gibt es keinen Abstand“ gilt höchstens näherungsweise und nur bei Besuchsgewichtung ab Fach 500: der Faktor reicht bei Sprungweite 100 bis 1,03, bei 400 bis 1,01 und bei 10 bis 1,14. Die 1,14 liegt über der Schwelle 1,10, unter der die App „kein nennenswerter Abstand“ sagt (eine erste Prüfung hatte 1,10 ergeben).
- Bei 50 Gruppen liegt Monte Carlo auch nach 10 000 Episoden nicht klar vorn (eine erste Messung mit anderer Zufallsquelle hatte das so gesehen).
- Bei **konstanter** Schrittweite zeigt sich die Startwert-Falle deutlich erst ab 10 Gruppen. Bei 5 Gruppen liegt TD mit Startwert 0,5 im gemessenen Lauf (Zufalls-Seed 2202) bei wenig Daten nicht klar hinten; bei 1 Episode ist Gradient-MC auf zwei von fünf weiteren Zufalls-Seeds knapp klar vorn (Messung dieser README, nicht im Test). Mit fallender Schrittweite ist Gradient-MC auch bei 5 Gruppen ab 10 Episoden klar vorn (10 Episoden: TD 0,594 gegen Gradient-MC 0,406).

## Ehrliche Grenzen

- **Ein Vehikel:** Alle Zahlen gelten für diesen Gang mit fast linearem Wert; für gekrümmte Werte, Wände oder zweidimensionale Zustände ist hier nichts gemessen.
- **Vorhersage, nicht Steuerung:** feste Politik, ohne Diskontierung.
- **Kreuzungspunkte nur bei Sprungweite 100** und nur an den neun gemessenen Datenmengen; dazwischen ist der Wechsel nicht genauer bestimmt.
- **Eine feste Ridge** für alle Gruppenzahlen, keine Wahl je Datenmenge.
- **Gitter der Schrittweiten:** Der größte Wert ist 1; Semi-Gradient-TD wählt ihn bei 1 oder 3 Episoden in einigen Zellen, größere Werte wurden nicht geprüft.
- **Keine Rechenzeit** verglichen (LSTD löst eine Gleichung je Auswertung, die Lerner mit Schrittweite nicht).

## Verifikation

209 Tests (`pytest tests`):

- **Orakel mit anderem Rechenweg** (`tests/test_oracle_td_fixpunkt.py`): wahrer Wert durch wiederholtes Anwenden des Bellman-Schritts statt Gleichungslösung, TD-Fixpunkt durch wiederholte erwartete TD-Aktualisierungen statt A w = b, beste Darstellung als gewichtetes Gruppenmittel, LSTD gegen die Gruppenkette aus den Daten, LSTD und kleinste Quadrate mit 40 000 Episoden gegen Fixpunkt und beste Darstellung.
- **Handbeispiel** (6 Fächer, 2 Gruppen, in Brüchen mit eigenem Gauß-Verfahren): quadratische Fehler 8/147 gegen 4/63.
- **Kern:** Fahrten und Statistik gegen eine Schleife in reinem Python, vektorisierter Lerner gegen die einfache Schleife, Kopien aus dem gemeinsamen Kern per Prüfsumme, SplitMix64 gegen reine Ganzzahlrechnung.
- **Messung:** ein Teil von `tdf_messung.json` wird neu gerechnet; `tools/erzeuge_messung.py --check` rechnet alles neu.
- **Zahlen:** `tests/test_claims.py` rechnet die Zahlen dieser README nach.
- **Oberfläche:** AppTest (Standard, Presets, Permalink, Regler am Minimum und Maximum, PDF), Layout, Footer, Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `tdf_td.py` | TD-Fixpunkt, Fahrten, LSTD, kleinste Quadrate, Lerner mit Schrittweite |
| `tdf_welt.py`, `tdf_rng.py` | Kopien aus dem gemeinsamen Kern der Reihe (Gang, Merkmale, SplitMix64) |
| `tdf_evaluation.py` | Kennzahlen und Verdikte |
| `tdf_visualization.py` | Plotly-Bilder (Achsen gesperrt) |
| `tdf_constants.py`, `tdf_presets.py`, `tdf_layout.py`, `tdf_pdf_export.py` | Konstanten, Presets und Permalink, fester Kopf, PDF auf Klick |
| `tools/erzeuge_messung.py`, `tdf_messung.json` | Messung erzeugen und prüfen |
| `modul_frisch.py` | Lädt geänderte Hilfsmodule nach einem Update neu |
| `tests/` | siehe oben |
| `.github/workflows/tests.yml`, `.streamlit/config.toml`, `requirements*.txt` | CI, Einstellungen, Abhängigkeiten |

## Bewusst nicht enthalten

- **Abgrenzung zu „mehrschritt-verfahrenswahl-demo“:** Dort steht der Abstand zwischen Fixpunkt und bester Darstellung für Gruppenmerkmale (Gruppengröße 2, 4 und 10) als Argument für die Schrittzahl n. Hier geht es um Fixpunkt, beste Darstellung, LSTD, Gewichtung, Sprungweite und den Wechsel über die Datenmenge.
- Kein TD(λ) und keine n-Schritt-Ziele, kein Steuern, kein Off-Policy-Lernen (dazu „Drei Zutaten: wenn Werte davonlaufen“), keine neuronalen Netze.

## Literatur

- R. S. Sutton, A. G. Barto: *Reinforcement Learning: An Introduction*, 2. Auflage, MIT Press 2018, Kapitel 9 zu Gradient-MC, TD-Fixpunkt und LSTD (in einer Textfassung gelesen, nicht im gedruckten Original).
- S. J. Bradtke, A. G. Barto: *Linear Least-Squares Algorithms for Temporal Difference Learning*, Machine Learning 22 (1996) (nur die Kurzfassung gelesen).
- J. N. Tsitsiklis, B. Van Roy: *An Analysis of Temporal-Difference Learning with Function Approximation*, IEEE Transactions on Automatic Control 42 (1997) (nicht im Original gelesen).

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 9711
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
