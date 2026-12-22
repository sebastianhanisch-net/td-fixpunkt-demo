"""Konstanten: Regler-Optionen, feste Annahmen der Messung, Farben und Voreinstellungen."""

# --- Das Vehikel -------------------------------------------------------------------------------------------------------------------------------
GRUPPEN = (5, 10, 20, 50, 100)          # Gruppenmerkmale: die 1 000 Fächer in so viele gleich große Blöcke
SPRUENGE = (10, 100, 400)               # größte Sprungweite des Gangs (exakte Rechnung)
SPRUNG_LERNEN = 100                     # Fahrten (Experimente 2 und 3) nur mit dieser Sprungweite
GEWICHTE = ("besuche", "gleich", "fach100")
GEWICHT_NAMEN = {"besuche": "Besuche ab Fach 500 (Start)", "gleich": "alle Fächer gleich", "fach100": "Besuche ab Fach 100"}
GEWICHT_KURZ = {"besuche": "Besuche ab Fach 500", "gleich": "gleiches Gewicht", "fach100": "Besuche ab Fach 100"}
ANDERE_MERKMALE = (("Fourier", 1), ("Fourier", 3), ("Fourier", 5), ("Fourier", 10), ("Fourier", 20), ("Polynom", 1), ("Polynom", 3), ("Polynom", 5))

# --- Die vorgerechnete Messung (tools/erzeuge_messung.py, Ergebnis in tdf_messung.json) --------------------------------------------------------
SEED_ABSTIMMEN = 1101                   # hier werden Ridge (einmal) und Schrittweiten gewählt
SEED_MESSEN = 2202                      # hier wird gemessen
LAEUFE = 100
LAEUFE_ABSTIMMEN = 20
RIDGE = 0.1                             # feste Ridge für LSTD und LSMC, ein Wert für alle Gruppenzahlen (gewählt auf SEED_ABSTIMMEN)
E_STAPEL = (1, 3, 10, 30, 100, 300, 1000, 3000, 10000)   # Datenmengen (Episoden) für LSTD und LSMC
E_SCHRITT = (1, 3, 10, 30, 100, 300, 1000, 3000)         # Datenmengen für die Lerner mit Schrittweite
E_REGLER = (10, 30, 100, 300, 1000, 3000, 10000)         # im Regler wählbar (Experiment 2)
ALPHA_GITTER = tuple(2.0 ** -k for k in range(15, -1, -1))   # konstante Schrittweiten, aus denen je Zelle die beste gewählt wird
STARTWERTE = (0.0, 0.5)
SCHRITTWEITEN = ("konstant", "1/n")
SCHRITT_NAMEN = {"konstant": "konstant (beste je Zelle)", "1/n": "fallend: 1 / Besuche der Gruppe"}
E_LIVE_SCHRITT = (30, 300)              # Einzellauf in Experiment 3: Werte nach so vielen Episoden
SCHWELLE_Z = 2.0                        # „klar vorn“ nur, wenn der gepaarte Unterschied größer als 2 Standardfehler ist
FAKTOR_KEIN = 1.10                      # Faktor darunter: „kein nennenswerter Abstand“
FAKTOR_DEUTLICH = 1.25                  # Faktor ab hier: deutlicher Abstand

SEED_MAX, DEFAULT_SEED = 999999, 2202

# --- Farben ------------------------------------------------------------------------------------------------------------------------------------
COLOR_WAHR = "#7f7f7f"
COLOR_BESTE = "#4c78a8"
COLOR_TD = "#2F6B65"
COLOR_MC = "#C0622B"
COLOR_LSTD = "#2F6B65"
COLOR_LSMC = "#C0622B"
COLOR_GMC = "#8C5A9E"

# --- Voreinstellungen (jede setzt alle Regler) ---------------------------------------------------------------------------------------------------
PRESETS = {
    "Der Abstand": {"gruppen": 10, "sprung": 100, "gewicht": "besuche", "episoden": 100, "schritt": "konstant", "startwert": 0.0, "seed": DEFAULT_SEED},
    "Grobe Gruppen": {"gruppen": 5, "sprung": 100, "gewicht": "besuche", "episoden": 100, "schritt": "konstant", "startwert": 0.0, "seed": DEFAULT_SEED},
    "Feine Gruppen": {"gruppen": 100, "sprung": 100, "gewicht": "besuche", "episoden": 1000, "schritt": "konstant", "startwert": 0.0, "seed": DEFAULT_SEED},
    "Kurze Sprünge": {"gruppen": 50, "sprung": 10, "gewicht": "besuche", "episoden": 1000, "schritt": "konstant", "startwert": 0.0, "seed": DEFAULT_SEED},
    "Weite Sprünge": {"gruppen": 10, "sprung": 400, "gewicht": "besuche", "episoden": 100, "schritt": "konstant", "startwert": 0.0, "seed": DEFAULT_SEED},
    "Startwert daneben": {"gruppen": 100, "sprung": 100, "gewicht": "besuche", "episoden": 30, "schritt": "konstant", "startwert": 0.5, "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Der Abstand": "10 Gruppen, Sprungweite 100: der TD-Fixpunkt liegt gut doppelt so weit von den wahren Werten entfernt wie die beste Darstellung; bei 100 Episoden sind LSTD und Monte Carlo etwa gleichauf.",
    "Grobe Gruppen": "5 Gruppen: der Fixpunkt ist mehr als doppelt so weit weg, und bei 100 Episoden liegt Monte Carlo klar vorn.",
    "Feine Gruppen": "100 Gruppen: der Fixpunkt liegt nur wenig über der besten Darstellung; bei 1 000 Episoden liegt LSTD vorn.",
    "Kurze Sprünge": "50 Gruppen und Sprungweite 10 (lange Fahrten): der Fixpunkt ist um ein Vielfaches schlechter als die beste Darstellung.",
    "Weite Sprünge": "Sprungweite 400 (Gegenfall): der Abstand zwischen Fixpunkt und bester Darstellung ist klein (10 Gruppen: Faktor 1,19).",
    "Startwert daneben": "100 Gruppen, alle Gewichte starten bei 0,5 statt 0: Semi-Gradient-TD ist bei wenig Daten hinter Gradient-Monte-Carlo.",
}
