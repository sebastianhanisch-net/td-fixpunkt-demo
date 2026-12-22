"""Verdikte als reine Funktionen, an handgesetzten Werten: Schwellen, Arten und die Zahlen im Text."""

import pytest

import tdf_constants as C
import tdf_evaluation as ev


def test_zahlen_und_aufzaehlung():
    assert ev.komma(-0.0001, 2) == "0,00"
    assert ev.mit_vorzeichen(0.0123, 3) == "+0,012" and ev.mit_vorzeichen(-0.0123, 3) == "-0,012" and ev.mit_vorzeichen(0.0001, 3) == "0,000"
    assert ev.tausender(10000) == "10 000"
    assert ev.aufzaehlung([1]) == "1" and ev.aufzaehlung([1, 3, 10000]) == "1, 3 und 10 000"


@pytest.mark.parametrize("faktor,art,anfang", [(1.0, "success", "**Fast.**"), (1.099, "success", "**Fast.**"), (1.10, "info", "**Nein, aber"),
                                              (1.249, "info", "**Nein, aber"), (1.25, "warning", "**Nein.**"), (2.15, "warning", "**Nein.**")])
def test_abstand_schwellen(faktor, art, anfang):
    a, text = ev.verdict_abstand(faktor, 0.05, 0.05 * faktor, 10, 100, "besuche")
    assert a == art and text.startswith(anfang)
    assert ev.komma(faktor, 2) in text and "10 Gruppen, Sprungweite 100, Besuche ab Fach 500" in text


def test_urteil_braucht_mehr_als_zwei_standardfehler():
    assert ev.urteil(0.02, 0.01, "A", "B") == "offen"
    assert ev.urteil(-0.0201, 0.01, "A", "B") == "A"
    assert ev.urteil(0.0201, 0.01, "A", "B") == "B"


def _zeile(e, d, se, u):
    return {"episoden": e, "d": d, "se": se, "urteil": u, "lstd": 0.1, "lsmc": 0.1}


def test_tempo_drei_faelle_und_das_fenster():
    zeilen = [_zeile(10, -0.01, 0.001, "LSTD"), _zeile(100, 0.001, 0.001, "offen"), _zeile(1000, 0.02, 0.001, "Monte Carlo")]
    a, t = ev.verdict_tempo(zeilen[0], zeilen, 10)
    assert a == "success" and "**LSTD liegt vorn**" in t and "-0,0100 ± 0,0010" in t
    a, t = ev.verdict_tempo(zeilen[1], zeilen, 10)
    assert a == "info" and t.startswith("**Offen**")
    a, t = ev.verdict_tempo(zeilen[2], zeilen, 10)
    assert a == "warning" and "**Monte Carlo liegt vorn**" in t and "1 000 Episoden" in t
    assert "LSTD klar vorn bei E = 10; Monte Carlo klar vorn bei E = 1 000; offen bei E = 100" in t
    assert ev.fenster_satz([_zeile(1, -1, 0.1, "LSTD")], "LSTD", "Monte Carlo") == "LSTD klar vorn bei E = 1; Monte Carlo nirgends klar vorn"


def _paare(*urteile):
    return [{"episoden": e, "urteil": u} for e, u in zip((10, 100, 1000), urteile)]


@pytest.mark.parametrize("startwert,urteile,art,anfang", [
    (0.0, ("Semi-Gradient-TD", "offen", "Semi-Gradient-TD"), "success", "**Semi-Gradient-TD ist bei keiner"),
    (0.0, ("Gradient-MC", "offen", "Semi-Gradient-TD"), "info", "**Es wechselt.**"),
    (0.5, ("Gradient-MC", "offen", "Semi-Gradient-TD"), "warning", "**Der Startwert kostet TD Vorsprung.**"),
    (0.5, ("Gradient-MC", "Gradient-MC", "offen"), "warning", "**Mit diesem Startwert liegt Gradient-MC vorn.**"),
    (0.0, ("Gradient-MC", "offen", "offen"), "warning", "**Gradient-MC liegt vorn, TD nirgends.**"),
    (0.0, ("offen", "offen", "offen"), "info", "**Kein klarer Unterschied.**"),
])
def test_schritt_faelle(startwert, urteile, art, anfang):
    a, t = ev.verdict_schritt(_paare(*urteile), 100, startwert, "konstant")
    assert a == art and t.startswith(anfang)
    assert f"Startwert {ev.komma(startwert, 1)}" in t and C.SCHRITT_NAMEN["konstant"] in t
