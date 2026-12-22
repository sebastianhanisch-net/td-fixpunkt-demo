"""Jede Zahl der README (und der festen App-Texte) wird hier nachgerechnet: exakte Zahlen neu aus dem Kern, Messzahlen aus `tdf_messung.json`
(deren Nachrechnung in `test_messung.py` und `tools/erzeuge_messung.py --check`)."""

from pathlib import Path

import numpy as np
import pytest

import tdf_constants as C
import tdf_evaluation as ev
import tdf_td as T

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------- exakte Zahlen

def _faktoren(sprung, gewicht):
    return [z["faktor"] for z in ev.tabelle_gruppen(sprung, gewicht)]


def test_fehler_und_faktor_bei_sprungweite_100():
    zeilen = ev.tabelle_gruppen(100, "besuche")
    assert [round(z["beste"], 4) for z in zeilen] == [0.1049, 0.0544, 0.0273, 0.0109, 0.0054]
    assert [round(z["td"], 4) for z in zeilen] == [0.2335, 0.1167, 0.0482, 0.0155, 0.0067]
    assert [round(z["faktor"], 2) for z in zeilen] == [2.22, 2.15, 1.77, 1.42, 1.24]
    f = [z["faktor"] for z in zeilen]
    assert f == sorted(f, reverse=True)                       # bei Sprungweite 100: je gröber, desto größer der Faktor


def test_faktoren_bei_sprungweite_10_und_400_und_keine_monotonie():
    assert [round(f, 1) for f in _faktoren(10, "besuche")] == [3.5, 6.4, 11.3, 18.9, 14.9]
    assert [round(f, 2) for f in _faktoren(400, "besuche")] == [1.02, 1.19, 1.09, 1.02, 1.01]
    for sprung in (10, 400):
        f = _faktoren(sprung, "besuche")
        assert f != sorted(f, reverse=True)


def test_faktoren_bei_anderer_gewichtung():
    assert [round(f, 2) for f in _faktoren(100, "gleich")] == [1.15, 1.06, 1.02, 1.0, 1.0]
    assert [round(f, 2) for f in _faktoren(100, "fach100")] == [3.57, 2.43, 1.6, 1.18, 1.08]
    assert [round(f, 1) for f in _faktoren(10, "gleich")] == [1.3, 1.3, 1.3, 1.2, 1.1]
    assert round(max(_faktoren(10, "fach100")), 1) == 31.8


def test_fehler_bei_gleichem_gewicht_und_besuchsgewicht_je_fuer_sich():
    """10 Gruppen, Sprungweite 100: 1,06 (gleich) und 2,43 (Besuche ab Fach 100)."""
    assert round(ev.loesung("Gruppen", 10, 100, "gleich").faktor, 2) == 1.06
    assert round(ev.loesung("Gruppen", 10, 100, "fach100").faktor, 2) == 2.43


@pytest.mark.parametrize("sprung,groesste", [(100, 1.03), (10, 1.14), (400, 1.01)])
def test_fourier_und_polynom_bei_besuchsgewicht(sprung, groesste):
    """Bereich über Fourier 1, 3, 5, 10, 20 und Polynom 1, 3, 5: Minimum 1,00, größter Faktor wie in der README (auf zwei Stellen)."""
    f = [z["faktor"] for z in ev.tabelle_andere(sprung, "besuche")]
    assert len(f) == len(C.ANDERE_MERKMALE) == 8
    assert min(f) >= 1.0 - 1e-9 and round(max(f), 2) == groesste
    assert f"bis {groesste:.2f}".replace(".", ",") in README


def test_fourier_und_polynom_bei_anderer_gewichtung_teils_gross():
    groesste = max(z["faktor"] for s in C.SPRUENGE for g in ("gleich", "fach100") for z in ev.tabelle_andere(s, g))
    assert round(groesste, 1) == 3.6 and "bis 3,6" in README


def test_zeilensumme_der_uebergaenge():
    """Zeilensumme 1 für Fächer mit Abstand mindestens J zum Rand, darunter nur näher am Rand (Formel-Expander der App)."""
    for sprung in C.SPRUENGE:
        summe = ev.gang(sprung).P.sum(axis=1)
        innen = np.zeros(len(summe), dtype=bool)
        innen[sprung:len(summe) - sprung] = True
        assert np.allclose(summe[innen], 1.0, rtol=0, atol=1e-12)
        assert np.all(summe[~innen] < 1.0 - 1e-12)
    assert "Zeilensumme höchstens $1$" in APP


def test_kacheln_haben_denselben_fixpunkt_wie_gruppen():
    """10 Kacheln × 4 Lagen spannen denselben Raum wie 40 Gruppen: gleiche Schätzung je Fach."""
    import tdf_welt as W
    x = W.lage(1000)
    phi = np.zeros((1000, 4 * 11))
    for k in range(4):
        idx = np.clip((x * 10 + k / 4).astype(int), 0, 10)
        phi[np.arange(1000), k * 11 + idx] = 1.0
    kacheln = T.loese_exakt(phi, ev.gang(100), ev.verteilung("besuche", 100))
    gruppen = T.loese_exakt(W.merkmale_gruppen(x, 40), ev.gang(100), ev.verteilung("besuche", 100))
    assert np.allclose(kacheln.v_td, gruppen.v_td, rtol=0, atol=1e-7) and np.allclose(kacheln.v_beste, gruppen.v_beste, rtol=0, atol=1e-7)


def test_handbeispiel_in_app():
    assert r"\tfrac{8}{147}" in APP and r"\tfrac{4}{63}" in APP and r"\tfrac76" in APP
    assert round((7 / 6) ** 0.5, 2) == 1.08 and "1,08" in APP


# ---------------------------------------------------------------- Messzahlen (tdf_messung.json)

DATEN = ev.messung()


def _stapel(g):
    return {z["episoden"]: z for z in ev.stapel_zeilen(DATEN, g)}


def _urteile(zeilen, wer):
    return [z["episoden"] for z in zeilen if z["urteil"] == wer]


ALLE_E = list(C.E_STAPEL)
KREUZUNG = {5: (10, None, 30), 10: (30, 100, 300), 20: (300, 1000, 3000), 50: (3000, 10000, None), 100: (10000, None, None)}
# g -> (LSTD klar vorn bis einschließlich, offen bei, Monte Carlo klar vorn ab)


@pytest.mark.parametrize("g", C.GRUPPEN)
def test_wer_wann_vorn_liegt(g):
    bis, offen, ab = KREUZUNG[g]
    zeilen = ev.stapel_zeilen(DATEN, g)
    assert _urteile(zeilen, "LSTD") == [e for e in ALLE_E if e <= bis]
    assert _urteile(zeilen, "offen") == ([offen] if offen else [])
    assert _urteile(zeilen, "Monte Carlo") == ([e for e in ALLE_E if ab and e >= ab])


@pytest.mark.parametrize("lam", ["0.01", "0.1", "1.0"])
def test_dieselben_urteile_bei_drei_ridge_werten(lam):
    for g in C.GRUPPEN:
        p = DATEN["stapel"]["gruppen"][str(g)]["ridge_probe"][lam]["lstd_minus_lsmc"]
        eigene = [ev.urteil(m, se, "LSTD", "Monte Carlo") for m, se in zip(p["mittel"], p["se"])]
        assert eigene == [z["urteil"] for z in ev.stapel_zeilen(DATEN, g)], g


def test_niveau_bei_wenig_daten_haengt_an_der_ridge():
    probe = lambda g, lam, e: DATEN["stapel"]["gruppen"][str(g)]["ridge_probe"][lam]["lstd"][ALLE_E.index(e)]
    assert [round(probe(5, lam, 1), 3) for lam in ("0.01", "0.1", "1.0")] == [0.888, 0.683, 0.351]
    assert [round(probe(100, lam, 100), 3) for lam in ("0.1", "1.0")] == [0.079, 0.127]


def test_grenzwerte_und_fehler_des_startwerts():
    z5 = _stapel(5)[10000]
    assert (round(z5["lstd"], 3), round(z5["lsmc"], 3)) == (0.234, 0.106)
    assert round(DATEN["stapel"]["fehler_start_0"], 3) == 0.405


def test_singulaer_und_schlechter_als_nicht_lernen_nach_einer_episode():
    erste = [_stapel(g)[1] for g in C.GRUPPEN]
    assert [round(100 * z["singulaer"]) for z in erste] == [74, 90, 98, 100, 100]
    assert [round(100 * z["schlechter_als_start"]) for z in erste] == [100, 99, 60, 4, 5]


# Experiment 3: g -> Datenmengen, bei denen Gradient-MC klar vorn liegt (konstante Schrittweite)
MC_VORN = {
    0.0: {5: [300, 1000, 3000], 10: [3000], 20: [], 50: [], 100: [3, 10, 30]},
    0.5: {5: [300, 1000, 3000], 10: [1, 3, 3000], 20: [1, 3, 10], 50: [1, 3, 10, 30], 100: [1, 3, 10, 30, 100]},
}


@pytest.mark.parametrize("w0", C.STARTWERTE)
@pytest.mark.parametrize("g", C.GRUPPEN)
def test_wann_gradient_mc_bei_konstanter_schrittweite_vorn_liegt(g, w0):
    zeilen = ev.schritt_zeilen(DATEN, g, w0, "konstant")
    assert _urteile(zeilen, "Gradient-MC") == MC_VORN[w0][g]


@pytest.mark.parametrize("w0,ab", [(0.0, 30), (0.5, 10)])
@pytest.mark.parametrize("g", C.GRUPPEN)
def test_mit_1_durch_n_liegt_gradient_mc_ab_einer_schwelle_vorn(g, w0, ab):
    zeilen = ev.schritt_zeilen(DATEN, g, w0, "1/n")
    assert _urteile(zeilen, "Gradient-MC") == [e for e in C.E_SCHRITT if e >= ab]


def test_einzelne_zahlen_der_schrittweiten():
    z = {x["episoden"]: x for x in ev.schritt_zeilen(DATEN, 100, 0.5, "konstant")}[30]
    assert (round(z["td"], 3), round(z["mc"], 3)) == (0.562, 0.335)
    z = {x["episoden"]: x for x in ev.schritt_zeilen(DATEN, 100, 0.0, "konstant")}[30]
    assert (round(z["td"], 3), round(z["mc"], 3)) == (0.311, 0.300)
    z = {x["episoden"]: x for x in ev.schritt_zeilen(DATEN, 5, 0.0, "1/n")}[3000]
    assert (round(z["td"], 3), round(z["mc"], 3)) == (0.293, 0.108)
    assert max(x["d"] for x in ev.schritt_zeilen(DATEN, 100, 0.0, "konstant") if x["urteil"] == "Gradient-MC") < 0.013


def test_fuenf_gruppen_mit_startwert_und_fallender_schrittweite():
    """README „Befunde und Korrekturen“: konstant bis 100 Episoden nie klar hinten, mit 1/n ab 10 klar hinten."""
    konstant = ev.schritt_zeilen(DATEN, 5, 0.5, "konstant")
    assert not [e for e in _urteile(konstant, "Gradient-MC") if e <= 100]
    z = {x["episoden"]: x for x in ev.schritt_zeilen(DATEN, 5, 0.5, "1/n")}[10]
    assert (round(z["td"], 3), round(z["mc"], 3), z["urteil"]) == (0.594, 0.406, "Gradient-MC")
    assert "TD 0,594 gegen Gradient-MC 0,406" in README


def test_wo_die_groesste_schrittweite_gewaehlt_wurde():
    """1 ist der größte Wert im Gitter; bei Semi-Gradient-TD wird er nur bei 1 oder 3 Episoden gewählt."""
    assert max(C.ALPHA_GITTER) == 1.0 and len(C.ALPHA_GITTER) == 16
    for zelle in DATEN["schritt"]["zellen"].values():
        z = zelle["konstant"]
        assert all(e <= 3 for e, a in zip(C.E_SCHRITT, z["td"]["alpha"]) if a == 1.0)
        assert not any(a in (C.ALPHA_GITTER[0], C.ALPHA_GITTER[-1]) for a in z["mc"]["alpha"])


# ---------------------------------------------------------------- Preset-Hilfetexte

def test_preset_hilfetexte_stimmen():
    f = lambda g, s: ev.loesung("Gruppen", g, s, "besuche").faktor
    assert 2.0 < f(10, 100) < 2.5 and _stapel(10)[100]["urteil"] == "offen"
    assert f(5, 100) > 2.0 and _stapel(5)[100]["urteil"] == "Monte Carlo"
    assert f(100, 100) < C.FAKTOR_DEUTLICH and _stapel(100)[1000]["urteil"] == "LSTD"
    assert f(50, 10) > 10
    assert f(10, 400) < C.FAKTOR_DEUTLICH and round(f(10, 400), 2) == 1.19 and "Faktor 1,19" in C.PRESET_HELP["Weite Sprünge"]
    z ={x["episoden"]: x for x in ev.schritt_zeilen(DATEN, 100, 0.5, "konstant")}
    assert all(z[e]["urteil"] == "Gradient-MC" for e in (1, 3, 10, 30, 100))


# ---------------------------------------------------------------- README

@pytest.mark.parametrize("text", ["| 5 | 0,1049 | 0,2335 | 2,22 |", "| 10 | 0,0544 | 0,1167 | 2,15 |", "| 20 | 0,0273 | 0,0482 | 1,77 |", "| 50 | 0,0109 | 0,0155 | 1,42 |",
                                  "| 100 | 0,0054 | 0,0067 | 1,24 |", "3,5 / 6,4 / 11,3 / 18,9 / 14,9", "1,02 / 1,19 / 1,09 / 1,02 / 1,01",
                                  "1,15 / 1,06 / 1,02 / 1,00 / 1,00", "3,57 / 2,43 / 1,60 / 1,18 / 1,08", "0,888 / 0,683 / 0,351",
                                  "74 bis 100 %", "0,562", "0,335", "0,293", "0,108"])
def test_readme_nennt_die_nachgerechneten_zahlen(text):
    assert text in README
