"""Randfälle: feinste Gruppen (ein Gewicht je Fach), eine einzige Gruppe, Sprung über den ganzen Gang, Startwerte, Zufalls-Seed an den Rändern, PDF mit Sonderzeichen."""

import numpy as np
import pytest

import tdf_constants as C
import tdf_evaluation as ev
import tdf_td as T
import tdf_welt as W
from tdf_pdf_export import bericht


def test_ein_gewicht_je_fach_ergibt_keinen_abstand():
    """Tabellarisch (so viele Gruppen wie Fächer): Fixpunkt und beste Darstellung sind der wahre Wert."""
    gang = W.gang(40, 4, start=19)
    lo = T.loese_exakt(W.merkmale_gruppen(W.lage(40), 40), gang, gang.mu)
    assert np.allclose(lo.v_td, gang.v, rtol=0, atol=1e-12) and np.allclose(lo.v_beste, gang.v, rtol=0, atol=1e-12)


def test_eine_einzige_gruppe():
    """Ein Gewicht für alles: beste Darstellung = gewichtetes Mittel; bei gleichem Gewicht und symmetrischem Gang sind beide 0."""
    gang = W.gang(100, 10, start=49)
    d = np.full(100, 0.01)
    lo = T.loese_exakt(np.ones((100, 1)), gang, d)
    assert lo.w_beste[0] == pytest.approx(0.0, abs=1e-12) and lo.w_td[0] == pytest.approx(0.0, abs=1e-12)
    assert lo.faktor == pytest.approx(1.0, abs=1e-9)


def test_sprung_von_einem_fach_hat_linearen_wert():
    gang = W.gang(30, 1, start=14)
    assert np.allclose(gang.v, -1 + 2 * (np.arange(30) + 1) / 31, rtol=0, atol=1e-12)


@pytest.mark.parametrize("seed", [0, C.SEED_MAX])
def test_einzellaeufe_an_den_raendern_des_zufalls_seeds(seed):
    lauf = ev.einzellauf_stapel(10, 10, seed)
    assert np.isfinite([lauf["fehler_lstd"], lauf["fehler_lsmc"]]).all()
    assert len(lauf["lstd"]) == len(lauf["lsmc"]) == len(lauf["v"]) == 1000


def test_startwert_bleibt_fuer_unbesuchte_gruppen_stehen():
    w = T.lerne(5, [0], 100, "td", "1/n", 0.5, (1,))[0, 0, 0]
    st = T.statistik(5, [0], (1,))
    assert np.all(w[st.n[0, 0] == 0] == 0.5) and (st.n[0, 0] == 0).any()


def test_pdf_vertraegt_sonderzeichen():
    pdf = bericht("Wohin TD läuft – Test", [("α ≥ λ", "φ → 1 ± 2 …")], [["a", "b"], ["1,0 × 10⁻³", "„Text“"]], [("Kopf", "**fett** ÷ √ ≈ ≤")])
    assert pdf[:4] == b"%PDF"
