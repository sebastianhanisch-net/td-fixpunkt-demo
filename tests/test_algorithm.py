"""Kern gegen Rechnungen in reinem Python: Gruppen, Fahrten, Statistik, LSTD/LSMC und die Lerner mit Schrittweite."""

import numpy as np
import pytest

import tdf_td as T
import tdf_welt as W


@pytest.mark.parametrize("g", [5, 10, 20, 50, 100])
def test_gruppe_je_fach_stimmt_mit_den_merkmalen_ueberein(g):
    phi = W.merkmale_gruppen(W.lage(1000), g)
    assert np.array_equal(np.argmax(phi, axis=1), T.gruppe_je_fach(g))
    assert np.array_equal(phi.sum(axis=0), np.full(g, 1000 // g))


def test_fahrten_gleich_der_schrittweisen_rechnung(fahrten_python):
    f = T.fahrten(5, [0, 1], 0, 40)
    start = np.concatenate([[0], np.cumsum(f.laenge)])
    for lauf in (0, 1):
        for e, (faecher, ertrag) in enumerate(fahrten_python[lauf]):
            i = lauf * 40 + e
            a, b = start[i], start[i + 1]
            assert f.s[a:b].tolist() == faecher
            assert f.s_next[a:b].tolist() == faecher[1:] + [-1]
            assert f.ertrag[i] == ertrag


def test_statistik_und_kumulierung_gegen_schleife(fahrten_python):
    """Besuche, Ertragssummen, Belohnungssummen und Übergänge je Datenmenge (1, 7, 40 Episoden), auf 100 Gruppen (je 10 Fächer)."""
    st = T.statistik(5, [0, 1], (1, 7, 40))
    for lauf in (0, 1):
        for h, E in enumerate((1, 7, 40)):
            n, g_sum, r_sum, u = np.zeros(100), np.zeros(100), np.zeros(100), np.zeros((100, 100))
            for faecher, ertrag in fahrten_python[lauf][:E]:
                for i, s in enumerate(faecher):
                    n[s // 10] += 1
                    g_sum[s // 10] += ertrag
                    if i + 1 < len(faecher):
                        u[s // 10, faecher[i + 1] // 10] += 1
                    else:
                        r_sum[s // 10] += ertrag
            assert np.array_equal(st.n[lauf, h], n)
            assert np.array_equal(st.g_summe[lauf, h], g_sum)
            assert np.array_equal(st.r_summe[lauf, h], r_sum)
            assert np.array_equal(st.uebergang[lauf, h], u)


def test_stapelgroesse_aendert_nichts():
    a = T.statistik(9, [0, 1, 2], (5, 20), block=3)
    b = T.statistik(9, [0, 1, 2], (5, 20), block=1000)
    for feld in ("n", "g_summe", "r_summe", "uebergang"):
        assert np.array_equal(getattr(a, feld), getattr(b, feld)), feld


def test_zusammenfassen_auf_grobe_gruppen():
    st = T.statistik(9, [0], (20,))
    grob = st.zusammengefasst(10)
    assert np.array_equal(grob.n[0, 0], st.n[0, 0].reshape(10, 10).sum(axis=1))
    assert grob.uebergang.sum() == st.uebergang.sum()
    with pytest.raises(ValueError):
        st.zusammengefasst(30)


@pytest.mark.parametrize("g", [5, 20])
def test_lstd_und_lsmc_gegen_die_definition(fahrten_python, g):
    """A = Summe phi(s)(phi(s) - phi(s'))', b = Summe phi(s) r; LSMC: kleinste Quadrate auf den Erträgen mit Ridge. Mit Merkmalsvektoren gerechnet."""
    st = T.statistik(5, [0], (40,)).zusammengefasst(g)
    phi = lambda s: np.eye(g)[s // (1000 // g)]
    A, b, X, y = np.zeros((g, g)), np.zeros(g), [], []
    for faecher, ertrag in fahrten_python[0]:
        for i, s in enumerate(faecher):
            ende = i + 1 == len(faecher)
            A += np.outer(phi(s), phi(s) - (0 if ende else phi(faecher[i + 1])))
            b += phi(s) * (ertrag if ende else 0.0)
            X.append(phi(s))
            y.append(ertrag)
    for lam in (0.1, 1.0):
        assert np.allclose(T.lstd(st, lam)[0, 0], np.linalg.solve(A + lam * np.eye(g), b), rtol=0, atol=1e-9)
        Xl = np.vstack([X, np.sqrt(lam) * np.eye(g)])
        yl = np.concatenate([y, np.zeros(g)])
        assert np.allclose(T.lsmc(st, lam)[0, 0], np.linalg.lstsq(Xl, yl, rcond=None)[0], rtol=0, atol=1e-9)


def test_lstd_braucht_eine_ridge():
    st = T.statistik(5, [0], (1,))
    with pytest.raises(ValueError):
        T.lstd(st, 0.0)


def test_unbesuchte_gruppe_ohne_ridge_ist_null_und_singulaer():
    st = T.statistik(5, [0], (1,))
    assert (st.n[0, 0] == 0).any()                       # eine einzige Fahrt besucht nicht alle 100 Gruppen
    w = T.lsmc(st, 0.0)[0, 0]
    assert np.all(w[st.n[0, 0] == 0] == 0.0)
    assert T.anteil_singulaer(st)[0] == 1.0


@pytest.mark.parametrize("verfahren", ["td", "mc"])
@pytest.mark.parametrize("alphas", [[0.01, 0.3], "1/n"])
def test_vektorisierter_lerner_gleich_der_einfachen_schleife(verfahren, alphas):
    aus = T.lerne(7, [0, 1, 2], 20, verfahren, alphas, 0.5, (3, 10, 40))
    for h, E in enumerate((3, 10, 40)):
        for a, alpha in enumerate([alphas] if alphas == "1/n" else alphas):
            for r in range(3):
                assert np.allclose(aus[h, a, r], T.lerne_einzel(7, r, 20, verfahren, alpha, 0.5, E), rtol=0, atol=1e-12)


def test_ein_td_und_ein_mc_schritt_von_hand(fahrten_python):
    """Eine Fahrt, 5 Gruppen, Schrittweite 1/2, Start 0: die Änderungen mit reinen Python-Zahlen nachgerechnet."""
    faecher, ertrag = fahrten_python[0][0]
    for verfahren in ("td", "mc"):
        w = [0.0] * 5
        for i, s in enumerate(faecher):
            g = s // 200
            if verfahren == "mc":
                ziel = ertrag
            else:
                ziel = ertrag if i + 1 == len(faecher) else w[faecher[i + 1] // 200]
            w[g] += 0.5 * (ziel - w[g])
        assert np.allclose(T.lerne(5, [0], 5, verfahren, [0.5], 0.0, (1,))[0, 0, 0], w, rtol=0, atol=1e-12)


def test_gradient_mc_mit_1_durch_n_ist_der_mittelwert_der_ertraege(fahrten_python):
    """Mit Schrittweite 1/n vergisst die erste Aktualisierung einer Gruppe den Startwert: übrig bleibt das Stichprobenmittel; unbesuchte Gruppen behalten ihn."""
    summe, zahl = np.zeros(20), np.zeros(20)
    for faecher, ertrag in fahrten_python[0][:12]:
        for s in faecher:
            summe[s // 50] += ertrag
            zahl[s // 50] += 1
    w = T.lerne(5, [0], 20, "mc", "1/n", 0.5, (12,))[0, 0, 0]
    erwartet = np.where(zahl > 0, summe / np.maximum(zahl, 1), 0.5)
    assert np.allclose(w, erwartet, rtol=0, atol=1e-12)


def test_falsche_eingaben():
    with pytest.raises(ValueError):
        T.lerne(1, [0], 5, "sarsa", [0.1], 0.0, (1,))
    with pytest.raises(ValueError):
        T.lerne(1, [0], 5, "td", "1/t", 0.0, (1,))
    with pytest.raises(ValueError):
        T.gewichtung("zufall", W.gang(20, 1))
