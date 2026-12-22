"""Die eingefrorene Messung `tdf_messung.json`: Aufbau, innere Stimmigkeit und Nachrechnen eines Teils auf demselben Weg (Band 1e-6).

Alles nachrechnen: `python tools/erzeuge_messung.py --check` (mehrere Minuten)."""

import json

import numpy as np
import pytest

import tdf_constants as C
import tdf_evaluation as ev
import tdf_td as T

DATEN = ev.messung()


def test_meta_und_aufbau():
    m = DATEN["meta"]
    assert (m["seed_abstimmen"], m["seed_messen"], m["laeufe"], m["laeufe_abstimmen"], m["ridge"], m["sprung"]) == (1101, 2202, 100, 20, 0.1, 100)
    assert C.SEED_ABSTIMMEN != C.SEED_MESSEN
    assert DATEN["stapel"]["episoden"] == list(C.E_STAPEL) and DATEN["schritt"]["episoden"] == list(C.E_SCHRITT)
    assert set(DATEN["stapel"]["gruppen"]) == {str(g) for g in C.GRUPPEN}
    assert set(DATEN["schritt"]["zellen"]) == {f"{g}|{w}" for g in C.GRUPPEN for w in C.STARTWERTE}
    assert set(C.E_REGLER) <= set(C.E_STAPEL) and set(C.E_LIVE_SCHRITT) <= set(C.E_SCHRITT)


def test_gepaarter_unterschied_ist_die_differenz_der_mittel():
    for z in DATEN["stapel"]["gruppen"].values():
        assert np.allclose(z["lstd_minus_lsmc"]["mittel"], np.subtract(z["lstd"]["mittel"], z["lsmc"]["mittel"]), rtol=0, atol=2e-8)
    for zelle in DATEN["schritt"]["zellen"].values():
        for modus in C.SCHRITTWEITEN:
            z = zelle[modus]
            assert np.allclose(z["td_minus_mc"]["mittel"], np.subtract(z["td"]["mittel"], z["mc"]["mittel"]), rtol=0, atol=2e-8)


def test_gewaehlte_schrittweiten_stehen_im_gitter():
    for zelle in DATEN["schritt"]["zellen"].values():
        for verfahren in ("td", "mc"):
            assert set(zelle["konstant"][verfahren]["alpha"]) <= set(C.ALPHA_GITTER)


@pytest.fixture(scope="module")
def stat_kurz():
    return T.statistik(C.SEED_MESSEN, range(C.LAEUFE), (1, 3, 10, 30, 100, 300))


@pytest.mark.parametrize("g", C.GRUPPEN)
def test_lstd_und_lsmc_bis_300_episoden_neu_gerechnet(stat_kurz, g):
    gang = ev.gang(100)
    s = stat_kurz.zusammengefasst(g)
    z = DATEN["stapel"]["gruppen"][str(g)]
    for name, w in (("lstd", T.lstd(s, C.RIDGE)), ("lsmc", T.lsmc(s, C.RIDGE))):
        err = T.fehler_je_lauf(w, gang)
        assert np.allclose(err.mean(axis=0), z[name]["mittel"][:6], rtol=0, atol=1e-6), name
        assert np.allclose(err.std(axis=0, ddof=1) / 10, z[name]["se"][:6], rtol=0, atol=1e-6), name
    assert np.allclose(T.anteil_singulaer(s), z["anteil_singulaer_ohne_ridge"][:6], rtol=0, atol=1e-12)


@pytest.mark.parametrize("g,w0", [(10, 0.0), (100, 0.5)])
def test_schrittweiten_zelle_bis_30_episoden_neu_gerechnet(g, w0):
    """Wahl der Schrittweite auf dem Abstimm-Seed und Messung auf dem Mess-Seed für E = 1, 3, 10, 30."""
    gang, E = ev.gang(100), (1, 3, 10, 30)
    z = DATEN["schritt"]["zellen"][f"{g}|{w0}"]
    for verfahren in ("td", "mc"):
        ab = T.fehler_je_lauf(T.lerne(C.SEED_ABSTIMMEN, range(C.LAEUFE_ABSTIMMEN), g, verfahren, C.ALPHA_GITTER, w0, E), gang).mean(axis=2)
        wahl = [C.ALPHA_GITTER[i] for i in ab.argmin(axis=1)]
        assert wahl == z["konstant"][verfahren]["alpha"][:4]
        eigene = sorted(set(wahl))
        me = T.fehler_je_lauf(T.lerne(C.SEED_MESSEN, range(C.LAEUFE), g, verfahren, eigene, w0, E), gang)
        mittel = [me[h, eigene.index(a)].mean() for h, a in enumerate(wahl)]
        assert np.allclose(mittel, z["konstant"][verfahren]["mittel"][:4], rtol=0, atol=1e-6)
        eins = T.fehler_je_lauf(T.lerne(C.SEED_MESSEN, range(C.LAEUFE), g, verfahren, "1/n", w0, E), gang)[:, 0]
        assert np.allclose(eins.mean(axis=1), z["1/n"][verfahren]["mittel"][:4], rtol=0, atol=1e-6)
