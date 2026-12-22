"""Wohin TD läuft - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

TD(0) mit Gruppenmerkmalen auf dem Gang mit 1 000 Fächern: Statt je Fach einen Wert zu speichern, lernt der Lerner je Gruppe ein Gewicht. Wohin läuft TD dann, verglichen mit
der besten Darstellung in denselben Merkmalen? Die exakte Rechnung läuft live; die Messreihen über 100 Läufe stehen vorgerechnet in `tdf_messung.json`
(`tools/erzeuge_messung.py`).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import tdf_constants as C
import tdf_evaluation as ev
from tdf_evaluation import komma, tausender
from tdf_layout import dunkles_design, kopf_css
from tdf_pdf_export import bericht
from tdf_presets import init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params
from tdf_visualization import figur_faktor, figur_fixpunkt, figur_schritt, figur_schritt_lauf, figur_stapel, figur_stapel_lauf

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Wohin TD läuft – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _lauf_stapel(gruppen, episoden, seed):
    return ev.einzellauf_stapel(gruppen, episoden, seed)


@st.cache_data(show_spinner=False)
def _lauf_schritt(gruppen, modus, startwert, seed):
    zeilen = {z["episoden"]: z for z in ev.schritt_zeilen(ev.messung(), gruppen, startwert, modus)}
    alphas = {e: (zeilen[e]["alpha_td"], zeilen[e]["alpha_mc"]) for e in C.E_LIVE_SCHRITT}
    return ev.einzellauf_schritt(gruppen, modus, startwert, seed, alphas)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in tdf_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧭 Wohin TD läuft")
st.markdown(
    """
Ein Roboter springt in einem **Gang mit 1 000 Fächern** zufällig nach links oder rechts, bis er den Gang verlässt (links: -1, rechts: +1). Gesucht ist für jedes Fach der **Wert**,
der erwartete Ausgang von dort aus. Statt 1 000 Zahlen lernt der Lerner nur **ein Gewicht je Fächergruppe**. **TD** (Lernen aus dem nächsten Fach) findet dann nicht die beste
mit diesen Gewichten mögliche Schätzung, sondern einen eigenen Punkt, den **TD-Fixpunkt**. Wie weit der daneben liegt, hängt an den Merkmalen, an der Sprungweite und daran,
welche Fächer wie oft zum Lernen kommen.

Weiter unten: **🔬 Wo liegt der Fixpunkt?**, **🔬 Holt Tempo den Nachteil auf?**, **🔬 Und mit Schrittweite?**, **🚧 Wo die Annahmen enden** und der Expander
**📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert TD mit Merkmalen", expanded=True):
    st.markdown(
        """
1. **Merkmale und Gewichte:** Die 1 000 Fächer werden in gleich große **Gruppen** geteilt. Jede Gruppe ist ein **Merkmal** mit einem **Gewicht**; die Schätzung eines Fachs ist das Gewicht seiner Gruppe.
2. **Beste Darstellung:** die Gewichte, die dem wahren Wert am nächsten kommen (mittlerer quadratischer Fehler). Weil alle Fächer einer Gruppe dieselbe Zahl bekommen, bleibt ein Rest.
3. **TD(0)** ändert nach jedem Sprung das Gewicht der gerade verlassenen Gruppe: *neuer Wert = alter Wert + α · (Belohnung + Wert des nächsten Fachs − alter Wert)*. α ist die **Schrittweite**.
   TD vergleicht also eine Schätzung mit einer anderen Schätzung (**Bootstrapping**).
4. **TD-Fixpunkt:** die Gewichte, bei denen sich diese Änderungen im Mittel aufheben. Er muss **nicht** mit der besten Darstellung übereinstimmen.
5. **Monte Carlo (MC)** wartet das Ende der Fahrt (eine **Episode**) ab und lernt aus dem tatsächlichen Ausgang. Die kleinsten Quadrate auf diesen Ausgängen nähern sich mit mehr Fahrten der besten Darstellung.
6. **LSTD und kleinste Quadrate** nutzen alle bisherigen Fahrten auf einmal, ohne Schrittweite: LSTD rechnet den Fixpunkt aus den Daten, die kleinsten Quadrate die beste Darstellung aus den Ausgängen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Merkmale und Gang**")
    gruppen = st.select_slider("Zahl der Gruppen", options=C.GRUPPEN, key="gruppen_wahl",
                               help="Je mehr Gruppen, desto feiner die Darstellung: 5 Gruppen zu je 200 Fächern bis 100 Gruppen zu je 10 Fächern.")
    sprung = st.select_slider("Größte Sprungweite", options=C.SPRUENGE, key="sprung_wahl",
                              help="Der Roboter springt um 1 bis so viele Fächer. Wirkt auf die exakte Rechnung oben und in Experiment 1; die Experimente 2 und 3 rechnen fest mit 100.")
    gewicht = st.selectbox("Gewichtung der Fächer (Experiment 1)", options=C.GEWICHTE, key="gewicht_wahl", format_func=C.GEWICHT_NAMEN.get,
                           help="Wie oft welches Fach zum Lernen kommt und wie stark es im Fehler zählt. „Besuche“: so oft, wie eine Fahrt es betritt.")
    st.markdown("**Datenmenge (Experiment 2)**")
    episoden = st.select_slider("Episoden", options=C.E_REGLER, key="episoden_wahl", format_func=tausender,
                                help="Wie viele Fahrten der Lerner gesehen hat.")
    st.markdown("**Schrittweite (Experiment 3)**")
    modus = st.selectbox("Schrittweite α", options=C.SCHRITTWEITEN, key="schritt_wahl", format_func=C.SCHRITT_NAMEN.get,
                         help="Konstant: die beste feste Schrittweite je Datenmenge, gewählt auf eigenen Läufen. Fallend: 1 geteilt durch die Zahl der bisherigen Besuche der Gruppe.")
    startwert = st.selectbox("Startwert aller Gewichte", options=C.STARTWERTE, key="startwert_wahl", format_func=lambda x: komma(x, 1),
                             help="Womit die Lerner mit Schrittweite beginnen. 0 liegt in der Mitte der wahren Werte, 0,5 nicht.")
    st.markdown("**Zufall der Einzelläufe**")
    seed = st.number_input("Zufalls-Seed", 0, C.SEED_MAX, key="seed_input", step=1)
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

sync_query_params({"gruppen_wahl": gruppen, "sprung_wahl": sprung, "gewicht_wahl": gewicht, "episoden_wahl": episoden, "schritt_wahl": modus,
                   "startwert_wahl": startwert, "seed_input": int(seed)})

loesung = ev.loesung("Gruppen", gruppen, sprung, gewicht)
daten = ev.messung()
stapel = ev.stapel_zeilen(daten, gruppen)
zeile = next(z for z in stapel if z["episoden"] == episoden)
schritt = ev.schritt_zeilen(daten, gruppen, startwert, modus)
art_abstand, text_abstand = ev.verdict_abstand(loesung.faktor, loesung.fehler_beste, loesung.fehler_td, gruppen, sprung, gewicht)
art_tempo, text_tempo = ev.verdict_tempo(zeile, stapel, gruppen)
art_schritt, text_schritt = ev.verdict_schritt(schritt, gruppen, startwert, modus)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3 = st.columns(3)
m1.metric("Fehler der besten Darstellung", komma(loesung.fehler_beste, 4))
m2.metric("Fehler des TD-Fixpunkts", komma(loesung.fehler_td, 4), delta=f"{ev.mit_vorzeichen(loesung.fehler_td - loesung.fehler_beste, 4)} gegen die beste Darstellung",
          delta_color="inverse")
m3.metric("Fixpunkt ÷ beste Darstellung", komma(loesung.faktor, 2), delta="Faktor", delta_color="off")
st.plotly_chart(figur_fixpunkt(ev.gang(sprung).v, loesung.v_beste, loesung.v_td), width="stretch", key="bild_fixpunkt")
st.caption(
    f"Exakt gerechnet (ohne Zufall): {gruppen} Gruppen, Sprungweite {sprung}, {C.GEWICHT_KURZ[gewicht]}. Fehler = Wurzel des mittleren quadratischen Fehlers, "
    "gewichtet wie die Aktualisierungen."
)
einstellungen = [("Gruppen", gruppen), ("Größte Sprungweite", sprung), ("Gewichtung", C.GEWICHT_NAMEN[gewicht]), ("Episoden (Experiment 2)", tausender(episoden)),
                 ("Schrittweite (Experiment 3)", C.SCHRITT_NAMEN[modus]), ("Startwert (Experiment 3)", komma(startwert, 1))]
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    tabelle = [["Gruppen", "beste Darstellung", "TD-Fixpunkt", "Faktor"]] + [
        [z["gruppen"], komma(z["beste"], 4), komma(z["td"], 4), komma(z["faktor"], 2)] for z in ev.tabelle_gruppen(sprung, gewicht)]
    pdf = bericht("Wohin TD läuft", einstellungen, tabelle,
                  [("Der Fixpunkt", text_abstand), ("Holt Tempo den Nachteil auf?", text_tempo), ("Mit Schrittweite", text_schritt)])
    st.download_button("⬇️ PDF herunterladen", data=pdf, file_name="wohin_td_laeuft.pdf", mime="application/pdf", key="pdf_laden")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Lernt TD die beste Darstellung?")
getattr(st, art_abstand)(text_abstand)

st.markdown("---")

# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Wo liegt der Fixpunkt?")
st.caption(f"Faktor des Fixpunkt-Fehlers über der besten Darstellung je Gruppenzahl (Sprungweite {sprung}, {C.GEWICHT_KURZ[gewicht]}); exakt gerechnet. Die gewählte Gruppenzahl ist kräftig gefärbt.")
tabelle_g = ev.tabelle_gruppen(sprung, gewicht)
st.plotly_chart(figur_faktor(tabelle_g, gruppen), width="stretch", key="bild_faktor")
st.markdown("**Derselbe Faktor für alle drei Sprungweiten** (Gewichtung wie oben):")
st.table([{"Größte Sprungweite": s, **{f"{z['gruppen']} Gruppen": komma(z["faktor"], 2) for z in ev.tabelle_gruppen(s, gewicht)}} for s in C.SPRUENGE])
st.caption("Kurze Sprünge bedeuten lange Fahrten, in denen TD viele Schätzungen aneinanderreiht; das ist eine Deutung, gemessen ist nur der Faktor.")

with st.expander("Andere Merkmalsarten: Fourier und Polynom (exakt)"):
    st.markdown(
        f"Dieselbe Rechnung mit anderen Merkmalen (Sprungweite {sprung}, {C.GEWICHT_KURZ[gewicht]}). Fourier der Ordnung k hat die Merkmale cos(π i x), i = 0 bis k, "
        "ein Polynom der Ordnung k die Potenzen (2x − 1)^i; x ist die Lage des Fachs zwischen 0 und 1."
    )
    st.table([{"Merkmale": f"{z['art']} {z['ordnung']}", "Gewichte": z["gewichte"], "beste Darstellung": komma(z["beste"], 5), "TD-Fixpunkt": komma(z["td"], 5),
               "Faktor": komma(z["faktor"], 3)} for z in ev.tabelle_andere(sprung, gewicht)])

with st.expander("Ein Beispiel von Hand: 6 Fächer, 2 Gruppen"):
    st.markdown(
        r"""
Gang mit 6 Fächern, Sprungweite 1, Gruppe 1 = Fächer 1 bis 3, Gruppe 2 = Fächer 4 bis 6, alle Fächer gleich gewichtet. Die wahren Werte sind $-\tfrac57, -\tfrac37, -\tfrac17, \tfrac17, \tfrac37, \tfrac57$.

| | Gewichte | mittlerer quadratischer Fehler |
|---|---|---|
| beste Darstellung | $\mp\tfrac37$ | $\tfrac{8}{147}$ |
| TD-Fixpunkt | $\mp\tfrac13$ | $\tfrac{4}{63}$ |

Der Fixpunkt ist nach dem quadratischen Fehler um das $\tfrac76$-Fache schlechter, nach seiner Wurzel um rund das 1,08-Fache.
        """
    )

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Holt Tempo den Nachteil auf?")
st.caption(
    f"Vorgerechnet: LSTD (nutzt die nächste Schätzung, läuft zum Fixpunkt) und Monte Carlo (kleinste Quadrate auf den Ausgängen, läuft zur besten Darstellung) auf **denselben** Fahrten. "
    f"Sprungweite {C.SPRUNG_LERNEN}, Fehler mit den Besuchen ab Fach 500, feste Ridge λ = {komma(C.RIDGE, 1)} für beide, Mittel über {C.LAEUFE} Läufe (Zufalls-Seed {C.SEED_MESSEN}), Band ± Standardfehler. "
    "Hängt von der Gruppenzahl ab; die gestrichelte Linie ist die gewählte Episodenzahl."
)
exakt_100 = ev.loesung("Gruppen", gruppen, C.SPRUNG_LERNEN, "besuche")
st.plotly_chart(figur_stapel(stapel, exakt_100.fehler_beste, exakt_100.fehler_td, episoden), width="stretch", key="bild_stapel")
getattr(st, art_tempo)(text_tempo)

st.markdown("**Wer liegt klar vorn?** (gepaarter Unterschied größer als zwei Standardfehler, sonst „offen“):")
karte = []
for g in C.GRUPPEN:
    z = ev.stapel_zeilen(daten, g)
    karte.append({"Gruppen": g, **{f"E = {tausender(x['episoden'])}": {"LSTD": "LSTD", "Monte Carlo": "MC", "offen": "offen"}[x["urteil"]] for x in z}})
st.table(karte)
erste = stapel[0]
st.caption(
    f"Gemessen mit Zufalls-Seed {C.SEED_MESSEN}; die Zellen am Übergang können sich mit einem anderen Zufalls-Seed um eine Stufe verschieben. "
    f"Ohne Ridge ist die Gleichung von LSTD nach 1 Episode in {komma(100 * erste['singulaer'], 0)} % der Läufe singulär ({gruppen} Gruppen). Mit λ = {komma(C.RIDGE, 1)} ist sie lösbar, "
    f"aber nach 1 Episode in {komma(100 * erste['schlechter_als_start'], 0)} % der Läufe schlechter als gar nicht zu lernen (Fehler des Startwerts 0: {komma(daten['stapel']['fehler_start_0'], 3)})."
)

st.markdown("**Ein einzelner Lauf, live gerechnet** (Zufalls-Seed aus der Seitenleiste; ein Lauf ist kein Befund):")
lauf = _lauf_stapel(gruppen, episoden, int(seed))
st.plotly_chart(figur_stapel_lauf(lauf), width="stretch", key="bild_stapel_lauf")
st.caption(f"Dieser Lauf, {gruppen} Gruppen, {tausender(episoden)} Episoden: Fehler LSTD {komma(lauf['fehler_lstd'], 4)}, Monte Carlo {komma(lauf['fehler_lsmc'], 4)}.")

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Und mit Schrittweite statt LSTD?")
st.caption(
    f"Vorgerechnet: Semi-Gradient-TD und Gradient-MC (beide ändern die Gewichte Schritt für Schritt mit einer Schrittweite), {gruppen} Gruppen, Sprungweite {C.SPRUNG_LERNEN}, "
    f"{C.LAEUFE} Läufe. " + (
        f"Die Schrittweite ist je Verfahren und Datenmenge die beste von {len(C.ALPHA_GITTER)} Werten, gewählt auf {C.LAEUFE_ABSTIMMEN} eigenen Läufen (Zufalls-Seed {C.SEED_ABSTIMMEN}), "
        f"gemessen auf Zufalls-Seed {C.SEED_MESSEN}." if modus == "konstant" else f"Die Schrittweite ist 1 / Zahl der bisherigen Besuche der Gruppe (Zufalls-Seed {C.SEED_MESSEN})."
    ) + " Gradient-MC und TD starten beide beim gewählten Startwert; LSTD (gestrichelt) hat keinen Startwert (seine Ridge zieht gegen 0)."
)
st.plotly_chart(figur_schritt(schritt), width="stretch", key="bild_schritt")
getattr(st, art_schritt)(text_schritt)
if modus == "konstant":
    with st.expander("Gewählte Schrittweiten"):
        st.table([{"Episoden": tausender(z["episoden"]), "Semi-Gradient-TD": f"{z['alpha_td']:.6g}".replace(".", ","),
                   "Gradient-MC": f"{z['alpha_mc']:.6g}".replace(".", ",")} for z in schritt])

st.markdown("**Ein einzelner Lauf, live gerechnet** (Zufalls-Seed aus der Seitenleiste):")
lauf_s = _lauf_schritt(gruppen, modus, startwert, int(seed))
st.plotly_chart(figur_schritt_lauf(lauf_s, C.E_LIVE_SCHRITT), width="stretch", key="bild_schritt_lauf")
st.caption(
    "Fehler dieses Laufs: " + "; ".join(
        f"nach {e} Episoden Semi-Gradient-TD {komma(lauf_s['fehler']['td', e], 3)}, Gradient-MC {komma(lauf_s['fehler']['mc', e], 3)}" for e in C.E_LIVE_SCHRITT
    ) + "."
)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Gruppenmerkmale** | Mit Fourier oder Polynom ist der Abstand bei Besuchsgewichtung klein, bei anderer Gewichtung teils groß (Expander in Experiment 1). |
| **Ein Gang mit fast linearem Wert** | Alle Zahlen gelten für diesen Gang; für gekrümmte Werte oder Trennwände ist hier nichts gemessen. |
| **Vorhersage bei fester Politik, ohne Diskontierung** | Für das Steuern (Verbessern der Politik) gelten andere Regeln. |
| **Die Gewichtung folgt der Politik** | Bei anderer Häufigkeit ändert sich der Fixpunkt (Experiment 1). Mit Gruppen bleibt TD dabei stabil; mit allgemeinen Merkmalen kann TD dann davonlaufen (Thema „Drei Zutaten“ dieser Reihe; hier nicht gemessen). |
| **Experimente 2 und 3 nur mit Sprungweite 100** | Wann Monte Carlo vorbeizieht, ist für andere Sprungweiten nicht gemessen. |
| **Feste Ridge für LSTD und Monte Carlo** | Bei wenig Daten hängen die Fehler an λ; die README nennt ein Beispiel für 0,01 und 1. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: ein Gang mit $n = 1000$ Fächern, Übergangsmatrix $P$ (Sprung um $1$ bis $J$ Fächer, je Richtung mit Wahrscheinlichkeit $1/(2J)$; Zeilensumme höchstens $1$, bei Fächern näher als $J$ am Rand liegt sie darunter und der Rest beendet die Fahrt), erwartete Belohnung je Schritt $r$, $\gamma = 1$.
Gesucht: Gewichte $w$, sodass $\Phi w$ den wahren Wert $v = (I - P)^{-1} r$ gut trifft.

| Symbol | Bedeutung |
|---|---|
| $\Phi$ | Merkmalsmatrix ($n \times g$); bei Gruppen steht in Zeile $s$ eine $1$ bei der Gruppe von $s$ |
| $w$ | Gewichte ($g$ Zahlen) |
| $d$ | Verteilung der Aktualisierungen über die Fächer |
| $D$ | Diagonalmatrix mit $d$ |
| $\mu$ | Anteil der Besuche ab Fach 500 |
| $J$ | größte Sprungweite |
| $\alpha$ | Schrittweite |
| $\lambda$ | Ridge |

**Fehlermaß.** $E(w) = \sqrt{\sum_s d(s)\,(\phi(s)^\top w - v(s))^2}$.

**Beste Darstellung.** $w^* = \arg\min_w E(w)^2$, also $\Phi^\top D \Phi\, w^* = \Phi^\top D v$.

**TD-Fixpunkt.** Die erwartete Änderung von TD(0) verschwindet: $A w = b$ mit $A = \Phi^\top D (I - P) \Phi$ und $b = \Phi^\top D r$.

**LSTD** ersetzt $A$ und $b$ durch die Summen über alle beobachteten Übergänge, $\hat A = \sum_t \phi(S_t)(\phi(S_t) - \phi(S_{t+1}))^\top$ und $\hat b = \sum_t \phi(S_t) R_{t+1}$ (am Fahrtende ist $\phi(S_{t+1}) = 0$), und löst
$(\hat A + \lambda I)\,w = \hat b$.

**Monte Carlo (kleinste Quadrate).** $w = \arg\min_w \sum_t (\phi(S_t)^\top w - G_t)^2 + \lambda \lVert w \rVert^2$ mit dem Ausgang $G_t$ der Fahrt.

**Semi-Gradient-TD:** $w \leftarrow w + \alpha\,(R_{t+1} + \phi(S_{t+1})^\top w - \phi(S_t)^\top w)\,\phi(S_t)$.
**Gradient-MC:** $w \leftarrow w + \alpha\,(G_t - \phi(S_t)^\top w)\,\phi(S_t)$.

**Literatur.** R. S. Sutton, A. G. Barto: *Reinforcement Learning: An Introduction*, 2. Auflage, MIT Press 2018, Kapitel 9 zu Gradient-MC, Semi-Gradient-TD, TD-Fixpunkt und LSTD (in einer Textfassung gelesen).
S. J. Bradtke, A. G. Barto: *Linear Least-Squares Algorithms for Temporal Difference Learning*, Machine Learning 22 (1996), nur in der Kurzfassung gelesen.
J. N. Tsitsiklis, B. Van Roy: *An Analysis of Temporal-Difference Learning with Function Approximation*, IEEE Transactions on Automatic Control 42 (1997), nicht im Original gelesen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
