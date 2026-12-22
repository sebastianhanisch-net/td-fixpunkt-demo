"""Orakel: Fixpunkt, beste Darstellung, LSTD und LSMC auf anderen Rechenwegen als der Kern.

Der Kern löst lineare Gleichungen (lstsq/solve) über die volle Übergangsmatrix. Hier wird stattdessen iteriert: Werte durch wiederholtes Anwenden des
Bellman-Schritts (ohne Matrix, mit Präfixsummen), der TD-Fixpunkt durch erwartete TD-Aktualisierungen, die beste Darstellung als gewichtetes Gruppenmittel,
und das Handbeispiel in Brüchen mit eigenem Gauß-Verfahren."""

from fractions import Fraction as F

import numpy as np
import pytest

import tdf_evaluation as ev
import tdf_td as T
import tdf_welt as W


# ---------------------------------------------------------------- eigene Bausteine (ohne die Übergangsmatrix)

def p_mal(v, J):
    """(P v)(s) = 1/(2J) * Summe über j = 1..J von v(s-j) und v(s+j), soweit die Fächer existieren; über Präfixsummen."""
    n = len(v)
    praefix = np.concatenate([[0.0], np.cumsum(v)])
    links = praefix[np.arange(n)] - praefix[np.maximum(np.arange(n) - J, 0)]
    rechts = praefix[np.minimum(np.arange(n) + J + 1, n)] - praefix[np.arange(n) + 1]
    return (links + rechts) / (2 * J)


def belohnung(n, J):
    """Erwartete Belohnung je Schritt: Anteil der Sprünge, die rechts hinausführen, minus Anteil links."""
    s = np.arange(n)
    raus_links = np.maximum(J - s, 0)
    raus_rechts = np.maximum(J - (n - 1 - s), 0)
    return (raus_rechts - raus_links) / (2 * J)


def wahre_werte(n, J, toleranz=1e-14):
    r = belohnung(n, J)
    v = np.zeros(n)
    for _ in range(2_000_000):
        neu = r + p_mal(v, J)
        if np.abs(neu - v).max() < toleranz:
            return neu
        v = neu
    raise AssertionError("Wertiteration nicht konvergiert")


def td_iteration(d, gruppe, g, J, toleranz=1e-13):
    """Erwartete TD-Aktualisierung je Gruppe, mit dem Gewicht der Gruppe normiert (Schrittweite 1), bis sich nichts mehr ändert."""
    n = len(d)
    r = belohnung(n, J)
    masse = np.bincount(gruppe, weights=d, minlength=g)
    w = np.zeros(g)
    for _ in range(500_000):
        v = w[gruppe]
        delta = r + p_mal(v, J) - v
        schritt = np.bincount(gruppe, weights=d * delta, minlength=g) / masse
        w = w + schritt
        if np.abs(schritt).max() < toleranz:
            return w
    raise AssertionError("TD-Iteration nicht konvergiert")


def test_p_mal_ist_die_uebergangsmatrix():
    g = W.gang(60, 7, start=29)
    v = np.sin(np.arange(60.0))
    assert np.allclose(p_mal(v, 7), g.P @ v, rtol=0, atol=1e-13)
    assert np.allclose(belohnung(60, 7), g.r, rtol=0, atol=1e-15)


def test_wahrer_wert_gegen_wertiteration_und_gegen_eigene_fahrten(fahrten_python):
    g = ev.gang(100)
    assert np.allclose(g.v, wahre_werte(1000, 100), rtol=0, atol=1e-9)
    f = T.fahrten(11, range(200), 0, 100)                                   # 20 000 Fahrten ab Fach 500
    se = f.ertrag.std(ddof=1) / np.sqrt(len(f.ertrag))
    assert abs(f.ertrag.mean() - g.v[499]) < 4 * se
    haeufig = np.bincount(f.s, minlength=1000) / len(f.s)
    assert np.abs(haeufig.cumsum() - g.mu.cumsum()).max() < 0.01            # Besuchsverteilung mu


@pytest.mark.parametrize("sprung,gewicht,g", [(100, "besuche", 5), (100, "besuche", 20), (100, "gleich", 10), (100, "fach100", 10), (400, "besuche", 10),
                                              (10, "besuche", 10)])
def test_fixpunkt_und_beste_darstellung_gegen_iteration_und_gruppenmittel(sprung, gewicht, g):
    d = ev.verteilung(gewicht, sprung)
    gruppe = np.arange(1000) // (1000 // g)
    lo = ev.loesung("Gruppen", g, sprung, gewicht)
    v = ev.gang(sprung).v
    mittel = np.bincount(gruppe, weights=d * v, minlength=g) / np.bincount(gruppe, weights=d, minlength=g)
    assert np.allclose(lo.w_beste, mittel, rtol=0, atol=1e-8)
    w_td = td_iteration(d, gruppe, g, sprung)
    assert np.allclose(lo.w_td, w_td, rtol=0, atol=1e-7)
    assert lo.fehler_td == pytest.approx(np.sqrt(d @ (w_td[gruppe] - v) ** 2), rel=1e-6)
    assert lo.faktor == pytest.approx(np.sqrt(d @ (w_td[gruppe] - v) ** 2) / np.sqrt(d @ (mittel[gruppe] - v) ** 2), rel=1e-6)
    assert lo.fehler_td >= lo.fehler_beste                                  # die beste Darstellung ist per Definition nie schlechter


# ---------------------------------------------------------------- Handbeispiel in Brüchen (PLAN, stueck2)

def _gauss(A, b):
    n = len(b)
    M = [[F(x) for x in A[i]] + [F(b[i])] for i in range(n)]
    for k in range(n):
        p = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        M[k] = [x / M[k][k] for x in M[k]]
        for i in range(n):
            if i != k:
                M[i] = [a - M[i][k] * c for a, c in zip(M[i], M[k])]
    return [M[i][n] for i in range(n)]


def test_handbeispiel_sechs_faecher_zwei_gruppen():
    A = [[F(int(i == j)) - (F(1, 2) if abs(i - j) == 1 else 0) for j in range(6)] for i in range(6)]
    r = [F(-1, 2) if i == 0 else F(1, 2) if i == 5 else F(0) for i in range(6)]
    v = _gauss(A, r)
    assert v == [F(-5, 7), F(-3, 7), F(-1, 7), F(1, 7), F(3, 7), F(5, 7)]
    P = [[F(int(i == j)) - A[i][j] for j in range(6)] for i in range(6)]
    g = [0, 0, 0, 1, 1, 1]
    d = F(1, 6)
    A2 = [[sum(d * (g[s] == a) * ((g[s] == b) - sum(P[s][t] * (g[t] == b) for t in range(6))) for s in range(6)) for b in (0, 1)] for a in (0, 1)]
    b2 = [sum(d * (g[s] == a) * r[s] for s in range(6)) for a in (0, 1)]
    assert (A2[0][0], A2[0][1], b2[0]) == (F(1, 6), F(-1, 12), F(-1, 12))
    td = _gauss(A2, b2)
    beste = [sum(v[s] for s in range(6) if g[s] == a) / 3 for a in (0, 1)]
    assert beste == [F(-3, 7), F(3, 7)] and td == [F(-1, 3), F(1, 3)]
    mse = lambda w: sum((v[s] - w[g[s]]) ** 2 for s in range(6)) / 6
    assert mse(beste) == F(8, 147) and mse(td) == F(4, 63) and mse(td) / mse(beste) == F(7, 6)
    # der Kern der Demo liefert dieselben Zahlen
    klein = W.gang(6, 1, start=2)
    phi = W.merkmale_gruppen(W.lage(6), 2)
    lo = T.loese_exakt(phi, klein, np.full(6, 1 / 6))
    assert np.allclose(lo.w_beste, [-3 / 7, 3 / 7], rtol=0, atol=1e-12)
    assert np.allclose(lo.w_td, [-1 / 3, 1 / 3], rtol=0, atol=1e-12)
    assert lo.fehler_td ** 2 == pytest.approx(4 / 63, rel=1e-12) and lo.fehler_beste ** 2 == pytest.approx(8 / 147, rel=1e-12)
    assert lo.faktor == pytest.approx((7 / 6) ** 0.5, rel=1e-12)


# ---------------------------------------------------------------- LSTD und LSMC gegen die Grenzwerte

@pytest.mark.parametrize("g", [10, 20])
def test_lstd_ist_der_fixpunkt_des_geschaetzten_modells(g):
    """Mit verschwindender Ridge: LSTD = TD-Fixpunkt der aus den Übergängen geschätzten Gruppenkette (Iteration mit den Häufigkeiten)."""
    st = T.statistik(3, [0], (2000,)).zusammengefasst(g)
    n, u, r = st.n[0, 0], st.uebergang[0, 0], st.r_summe[0, 0]
    w = np.zeros(g)
    for _ in range(100_000):
        neu = (r + u @ w) / n
        if np.abs(neu - w).max() < 1e-14:
            break
        w = neu
    assert np.allclose(T.lstd(st, 1e-9)[0, 0], w, rtol=0, atol=1e-7)


@pytest.mark.parametrize("g", [5, 10, 20])
def test_viele_episoden_fuehren_lstd_zum_fixpunkt_und_lsmc_zur_besten_darstellung(g):
    gang = ev.gang(100)
    st = T.statistik(11, [0], (40000,)).zusammengefasst(g)
    lo = ev.loesung("Gruppen", g, 100, "besuche")
    e_td = T.fehler_je_lauf(T.lstd(st, 0.1)[0, 0], gang)
    e_mc = T.fehler_je_lauf(T.lsmc(st, 0.1)[0, 0], gang)
    assert abs(float(e_td) - lo.fehler_td) < 0.004
    assert abs(float(e_mc) - lo.fehler_beste) < 0.004
    abstand = lambda w, ziel: float(np.sqrt(np.bincount(np.arange(1000) // (1000 // g), weights=gang.mu) @ (w - ziel) ** 2))
    assert abstand(T.lstd(st, 0.1)[0, 0], lo.w_td) < abstand(T.lstd(st, 0.1)[0, 0], lo.w_beste)
    assert abstand(T.lsmc(st, 0.1)[0, 0], lo.w_beste) < abstand(T.lsmc(st, 0.1)[0, 0], lo.w_td)


@pytest.mark.parametrize("sprung", [10, 100])
def test_besuche_ab_fach_100_wie_beim_neu_gebauten_gang(sprung):
    """Die App rechnet die Besuchsverteilung aus der vorhandenen Matrix; der Kern baut den Gang mit anderem Start neu."""
    assert np.allclose(ev.verteilung("fach100", sprung), W.gang(1000, sprung, start=99).mu, rtol=0, atol=1e-13)
    assert np.allclose(ev.besuche_ab(sprung, 500), ev.gang(sprung).mu, rtol=0, atol=1e-13)
