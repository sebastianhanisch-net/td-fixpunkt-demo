"""Presets: vollständig, Werte unter den Reglern wählbar, und je Preset die erwartete Verdiktzeile aller drei Experimente."""

import pytest

import tdf_constants as C
import tdf_evaluation as ev
import tdf_presets as P

# Preset -> (Art, Textanfang) der Verdikte zu Experiment 1, 2 und 3
NEIN, KLEIN = ("warning", "**Nein.**"), ("info", "**Nein, aber")
OFFEN, LSTD, MC = ("info", "**Offen**"), ("success", "**LSTD liegt vorn**"), ("warning", "**Monte Carlo liegt vorn**")
WECHSELT, NIE_HINTER, STARTWERT = ("info", "**Es wechselt.**"), ("success", "**Semi-Gradient-TD ist bei keiner"), ("warning", "**Der Startwert kostet TD Vorsprung.**")
ERWARTET = {
    "Der Abstand": (NEIN, OFFEN, WECHSELT),
    "Grobe Gruppen": (NEIN, MC, WECHSELT),
    "Feine Gruppen": (KLEIN, LSTD, WECHSELT),
    "Kurze Sprünge": (NEIN, LSTD, NIE_HINTER),
    "Weite Sprünge": (KLEIN, OFFEN, WECHSELT),
    "Startwert daneben": (KLEIN, LSTD, STARTWERT),
}


def _verdikte(p):
    lo = ev.loesung("Gruppen", p["gruppen"], p["sprung"], p["gewicht"])
    daten = ev.messung()
    stapel = ev.stapel_zeilen(daten, p["gruppen"])
    zeile = next(z for z in stapel if z["episoden"] == p["episoden"])
    schritt = ev.schritt_zeilen(daten, p["gruppen"], p["startwert"], p["schritt"])
    return (ev.verdict_abstand(lo.faktor, lo.fehler_beste, lo.fehler_td, p["gruppen"], p["sprung"], p["gewicht"]),
            ev.verdict_tempo(zeile, stapel, p["gruppen"]),
            ev.verdict_schritt(schritt, p["gruppen"], p["startwert"], p["schritt"]))


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_ist_vollstaendig_und_waehlbar(name):
    p = C.PRESETS[name]
    assert set(p) == set(P.PRESET_KEYS)
    for key, state_key in P.PRESET_KEYS.items():
        spec = P.SETTING_SPECS[state_key]
        if spec.options is not None:
            assert p[key] in spec.options, (name, key)
        else:
            assert spec.lo <= p[key] <= spec.hi, (name, key)


def test_standard_preset_ist_die_standardeinstellung():
    p = next(iter(C.PRESETS.values()))
    assert all(p[key] == P.SETTING_SPECS[state_key].default for key, state_key in P.PRESET_KEYS.items())


def test_jedes_preset_hat_einen_hilfetext():
    assert set(C.PRESET_HELP) == set(C.PRESETS) == set(ERWARTET)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_verdiktzeilen_je_preset(name):
    for (art, text), (erwartete_art, anfang) in zip(_verdikte(C.PRESETS[name]), ERWARTET[name]):
        assert art == erwartete_art and text.startswith(anfang), (name, art, text)
