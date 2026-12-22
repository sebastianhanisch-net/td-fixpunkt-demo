"""AppTest: Standard, jedes Preset, Permalink, alle Regler am Minimum und am Maximum, PDF auf Klick."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import tdf_constants as C
import tdf_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(params=None) -> AppTest:
    at = AppTest.from_file(APP)
    for k, v in (params or {}).items():
        at.query_params[k] = v
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _ohne_fehler(at):
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_standard_zeigt_alle_bilder_und_die_vier_abschnitte():
    at = _app()
    _ohne_fehler(at)
    assert len(at.get("plotly_chart")) == 6                  # Fixpunkt, Faktor, Fehlerkurven, Einzellauf, Schrittweite, Einzellauf Schritt
    titel = [s.value for s in at.subheader]
    assert [t for t in titel if "Experiment" in t] and any("Annahmen enden" in t for t in titel)
    assert [m.label for m in at.metric] == ["Fehler der besten Darstellung", "Fehler des TD-Fixpunkts", "Fixpunkt ÷ beste Darstellung"]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    _ohne_fehler(at)


def test_permalink_wird_uebernommen_und_begrenzt():
    at = _app({"gruppen": "50", "sprung": "10", "gewicht": "gleich", "episoden": "3000", "schritt": "1/n", "start": "0.5", "seed": "99999999"})
    _ohne_fehler(at)
    assert at.sidebar.select_slider(key="gruppen_wahl").value == 50
    assert at.sidebar.select_slider(key="sprung_wahl").value == 10
    assert at.sidebar.selectbox(key="gewicht_wahl").value == "gleich"
    assert at.sidebar.select_slider(key="episoden_wahl").value == 3000
    assert at.sidebar.selectbox(key="schritt_wahl").value == "1/n"
    assert at.sidebar.selectbox(key="startwert_wahl").value == 0.5
    assert at.sidebar.number_input(key="seed_input").value == C.SEED_MAX


def test_permalink_mit_unsinn_bleibt_beim_standard():
    at = _app({"gruppen": "7", "sprung": "abc", "gewicht": "nix", "episoden": "11", "start": "0.3", "seed": "-5"})
    _ohne_fehler(at)
    assert at.sidebar.select_slider(key="gruppen_wahl").value == 10
    assert at.sidebar.select_slider(key="sprung_wahl").value == 100
    assert at.sidebar.selectbox(key="gewicht_wahl").value == "besuche"
    assert at.sidebar.select_slider(key="episoden_wahl").value == 100
    assert at.sidebar.selectbox(key="startwert_wahl").value == 0.0
    assert at.sidebar.number_input(key="seed_input").value == 0


def test_alle_regler_am_minimum_und_am_maximum():
    for wahl in (0, -1):
        at = _app()
        for state_key, spec in P.SETTING_SPECS.items():
            if spec.options is None:
                at.sidebar.number_input(key=state_key).set_value(spec.lo if wahl == 0 else spec.hi)
            else:
                art = "selectbox" if state_key in ("gewicht_wahl", "schritt_wahl", "startwert_wahl") else "select_slider"
                getattr(at.sidebar, art)(key=state_key).set_value(spec.options[wahl])
        at.run(timeout=TIMEOUT)
        _ohne_fehler(at)


def test_neuer_zufalls_seed():
    at = _app()
    next(b for b in at.sidebar.button if "Neuer Zufalls-Seed" in b.label).click().run(timeout=TIMEOUT)
    _ohne_fehler(at)


def test_pdf_erst_auf_klick():
    at = _app()
    assert not at.get("download_button")
    at.button(key="pdf_knopf").click().run(timeout=TIMEOUT)
    _ohne_fehler(at)
    assert len(at.get("download_button")) == 1
