"""Rechenkern: exakter TD-Fixpunkt und beste Darstellung, Fahrten im Gang, LSTD, LSMC und die Lerner mit Schrittweite.

Gruppenmerkmale: die 1 000 Fächer werden in g gleich große Gruppen geteilt (g teilt 1 000), je Gruppe ein Gewicht. Die Statistik der Fahrten wird auf der feinsten
Stufe (100 Gruppen) gesammelt; jede gröbere Stufe (50, 20, 10, 5) ist die exakte Summe daraus."""

from dataclasses import dataclass

import numpy as np

import tdf_constants as C
import tdf_welt as W

N_FAECHER = W.GANG_N
G_FEIN = 100                 # feinste Gruppenzahl; alle angebotenen Gruppenzahlen teilen sie
TMAX = 8192                  # Zählerabstand je Episode (Schritte einer Episode bei Sprungweite 100 liegen weit darunter)


# ---------------------------------------------------------------- exakt (ohne Zufall)

def gruppe_je_fach(g: int) -> np.ndarray:
    """Gruppennummer je Fach: g gleich große Blöcke."""
    return np.arange(N_FAECHER) // (N_FAECHER // g)


def gewichtung(art: str, gang: W.Gang, gang_fach100: W.Gang | None = None) -> np.ndarray:
    """Verteilung d der Aktualisierungen: 'besuche' = Besuche ab Fach 500, 'gleich' = alle Fächer gleich, 'fach100' = Besuche ab Fach 100."""
    if art == "besuche":
        return gang.mu
    if art == "gleich":
        return np.full(gang.n, 1.0 / gang.n)
    if art == "fach100":
        return gang_fach100.mu
    raise ValueError(art)


@dataclass(frozen=True)
class Loesung:
    """Beide exakten Lösungen für eine Merkmalsmatrix und eine Verteilung d; Fehler = Wurzel des mit d gewichteten mittleren quadratischen Wertfehlers."""
    w_beste: np.ndarray
    w_td: np.ndarray
    v_beste: np.ndarray   # (n,) Schätzung je Fach der besten Darstellung
    v_td: np.ndarray      # (n,) Schätzung je Fach des TD-Fixpunkts
    fehler_beste: float
    fehler_td: float

    @property
    def faktor(self) -> float:
        return self.fehler_td / self.fehler_beste


def loese_exakt(phi: np.ndarray, gang: W.Gang, d: np.ndarray) -> Loesung:
    """Beste Darstellung (Projektion) und TD-Fixpunkt (Lösung von A w = b) mit derselben Verteilung d."""
    wb = W.beste_gewichte(phi, gang.v, d)
    wt = W.td_fixpunkt(phi, gang.P, gang.r, d)
    return Loesung(wb, wt, phi @ wb, phi @ wt, W.fehler(phi, wb, gang.v, d), W.fehler(phi, wt, gang.v, d))


# ---------------------------------------------------------------- Fahrten

@dataclass(frozen=True)
class Fahrten:
    """Alle Fahrten der Episoden ep_von..ep_bis-1 für mehrere Läufe, je Fahrt (Lauf, Episode) am Stück und in Schrittfolge.

    s, s_next: Fächer (s_next = -1: die Fahrt endet); ertrag: Endbelohnung je Fahrt; laenge: Schritte je Fahrt. Fahrt i gehört zu Lauf i // n_ep
    und Episode ep_von + i % n_ep."""
    s: np.ndarray
    s_next: np.ndarray
    ertrag: np.ndarray
    laenge: np.ndarray
    n_ep: int
    ep_von: int

    @property
    def fahrt_je_schritt(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.laenge)), self.laenge)


def fahrten(seed: int, laeufe, ep_von: int, ep_bis: int, sprung: int = C.SPRUNG_LERNEN) -> Fahrten:
    """Simuliert die Fahrten aller Läufe und Episoden gleichzeitig (ein Schritt aller noch laufenden Fahrten auf einmal). Der Würfel eines Schritts hängt nur
    von (Zufalls-Seed, Lauf, Episode, Schritt) ab, nicht von der Stapelgröße."""
    laeufe = np.asarray(laeufe)
    n_ep = ep_bis - ep_von
    lauf = np.repeat(laeufe, n_ep)
    ep = np.tile(np.arange(ep_von, ep_bis), len(laeufe))
    m = len(lauf)
    s = np.full(m, W.GANG_START)
    ertrag = np.zeros(m)
    laenge = np.zeros(m, np.int64)
    aktiv = np.arange(m)
    spuren = []
    t = 0
    while aktiv.size:
        if t >= TMAX:
            raise RuntimeError(f"Fahrt länger als {TMAX} Schritte: Zählerabstand zu klein")
        neu, belohnung, fertig = W.gang_schritt(seed, lauf[aktiv], ep[aktiv] * TMAX + t, s[aktiv], n=N_FAECHER, sprung=sprung)
        spuren.append((aktiv, s[aktiv].astype(np.int16), neu.astype(np.int16)))
        enden = aktiv[fertig]
        ertrag[enden] = belohnung[fertig]
        laenge[enden] = t + 1
        s[aktiv] = neu
        aktiv = aktiv[~fertig]
        t += 1
    start = np.concatenate([[0], np.cumsum(laenge)])
    alle_s = np.zeros(start[-1], np.int16)
    alle_n = np.zeros(start[-1], np.int16)
    for t, (spur, s_t, n_t) in enumerate(spuren):
        alle_s[start[spur] + t] = s_t
        alle_n[start[spur] + t] = n_t
    return Fahrten(alle_s, alle_n, ertrag, laenge, n_ep, ep_von)


# ---------------------------------------------------------------- Statistik für LSTD und LSMC

@dataclass(frozen=True)
class Statistik:
    """Summen je Lauf und Datenmenge (kumuliert): n (Besuche je Gruppe), g_summe (Erträge), r_summe (Belohnungen), uebergang (Gruppe -> Gruppe)."""
    episoden: tuple
    n: np.ndarray          # (R, H, g)
    g_summe: np.ndarray    # (R, H, g)
    r_summe: np.ndarray    # (R, H, g)
    uebergang: np.ndarray  # (R, H, g, g)

    def zusammengefasst(self, g: int) -> "Statistik":
        """Dieselben Daten, auf g Gruppen summiert (g muss die Gruppenzahl teilen)."""
        fein = self.n.shape[-1]
        if fein % g:
            raise ValueError(f"{g} Gruppen teilen {fein} nicht")
        k = fein // g
        kopf = self.n.shape[:-1]
        summe = lambda a: a.reshape(*kopf, g, k).sum(axis=-1)
        u = self.uebergang.reshape(*kopf, g, k, g, k).sum(axis=(-3, -1))
        return Statistik(self.episoden, summe(self.n), summe(self.g_summe), summe(self.r_summe), u)


def statistik(seed: int, laeufe, episoden, sprung: int = C.SPRUNG_LERNEN, block: int = 0) -> Statistik:
    """Sammelt die Statistik auf 100 Gruppen für die Datenmengen `episoden` (aufsteigend; je Lauf die ersten E Episoden)."""
    cp = np.asarray(episoden)
    R, H, G = len(laeufe), len(cp), G_FEIN
    block = block or max(1, 100000 // R)
    n = np.zeros(R * H * G)
    g_summe = np.zeros(R * H * G)
    r_summe = np.zeros(R * H * G)
    u = np.zeros(R * H * G * G)
    teiler = N_FAECHER // G
    for a in range(0, int(cp[-1]), block):
        b = min(a + block, int(cp[-1]))
        f = fahrten(seed, laeufe, a, b, sprung)
        fahrt = f.fahrt_je_schritt
        lauf_i = fahrt // f.n_ep
        h = np.searchsorted(cp, a + fahrt % f.n_ep, side="right")
        basis = (lauf_i * H + h) * G + f.s // teiler
        ertrag = f.ertrag[fahrt]
        ende = f.s_next < 0
        n += np.bincount(basis, minlength=len(n))
        g_summe += np.bincount(basis, weights=ertrag, minlength=len(n))
        r_summe += np.bincount(basis[ende], weights=ertrag[ende], minlength=len(n))
        u += np.bincount(basis[~ende] * G + f.s_next[~ende] // teiler, minlength=len(u))
    form = lambda a: a.reshape(R, H, G).cumsum(axis=1)
    return Statistik(tuple(int(e) for e in cp), form(n), form(g_summe), form(r_summe), u.reshape(R, H, G, G).cumsum(axis=1))


def lsmc(st: Statistik, ridge: float) -> np.ndarray:
    """Kleinste Quadrate auf den Monte-Carlo-Erträgen mit Gruppenmerkmalen: w = Summe der Erträge / (Besuche + ridge); unbesuchte Gruppe ohne Ridge: 0."""
    nenner = st.n + ridge
    return np.divide(st.g_summe, nenner, out=np.zeros_like(st.g_summe), where=nenner > 0)


def lstd_matrix(st: Statistik) -> np.ndarray:
    """A = Summe phi(s) (phi(s) - phi(s'))' über alle Übergänge (am Fahrtende ist phi(s') = 0): Diagonale Besuche minus Übergangszählungen."""
    g = st.n.shape[-1]
    return st.n[..., None] * np.eye(g) - st.uebergang


def lstd(st: Statistik, ridge: float) -> np.ndarray:
    """(A + ridge I) w = b mit b = Summe phi(s) r. Mit ridge > 0 ist die Matrix bei Gruppenmerkmalen immer regulär (diagonaldominant)."""
    if ridge <= 0:
        raise ValueError("LSTD hier nur mit ridge > 0; ohne Ridge siehe anteil_singulaer")
    g = st.n.shape[-1]
    return np.linalg.solve(lstd_matrix(st) + ridge * np.eye(g), st.r_summe[..., None])[..., 0]


def anteil_singulaer(st: Statistik) -> np.ndarray:
    """Je Datenmenge der Anteil der Läufe, in denen A (ohne Ridge) singulär ist."""
    g = st.n.shape[-1]
    return (np.linalg.matrix_rank(lstd_matrix(st)) < g).mean(axis=0)


def fehler_je_lauf(w: np.ndarray, gang: W.Gang) -> np.ndarray:
    """Besuchsgewichtete Wurzel des mittleren quadratischen Wertfehlers für Gewichte (..., g)."""
    g = w.shape[-1]
    v = w[..., gruppe_je_fach(g)]
    return np.sqrt((v - gang.v) ** 2 @ gang.mu)


# ---------------------------------------------------------------- Lerner mit Schrittweite

def _abschnitt(seed, laeufe, von, bis):
    """Schrittfolgen der Episoden von..bis-1 je Lauf als aufgefüllte Matrizen (L, R): Fach, Folgefach (-1 Ende), Ertrag der Fahrt, Länge je Lauf."""
    f = fahrten(seed, laeufe, von, bis)
    R = len(laeufe)
    je_lauf = f.laenge.reshape(R, f.n_ep).sum(axis=1)
    L = int(je_lauf.max())
    S = np.zeros((L, R), np.int16)
    Sn = np.full((L, R), -1, np.int16)
    G = np.zeros((L, R), np.float32)
    ertrag = f.ertrag[f.fahrt_je_schritt]
    anfang = np.concatenate([[0], np.cumsum(je_lauf)])
    for r in range(R):
        a, b = anfang[r], anfang[r + 1]
        S[:b - a, r], Sn[:b - a, r], G[:b - a, r] = f.s[a:b], f.s_next[a:b], ertrag[a:b]
    return S, Sn, G, je_lauf


def abschnitte(seed: int, laeufe, episoden) -> list:
    """Die Fahrten zwischen je zwei Datenmengen, einmal berechnet und für mehrere `lerne`-Aufrufe wiederverwendbar."""
    grenzen = [0, *episoden]
    return [_abschnitt(seed, laeufe, a, b) for a, b in zip(grenzen, grenzen[1:])]


def lerne(seed: int, laeufe, g: int, verfahren: str, alphas, w0: float, episoden, fertig: list | None = None) -> np.ndarray:
    """Semi-Gradient-TD ('td') oder Gradient-MC ('mc') mit Gruppenmerkmalen; alle Läufe und Schrittweiten gleichzeitig.

    `alphas`: Liste konstanter Schrittweiten oder die Zeichenkette '1/n' (Schrittweite 1 / Zahl der bisherigen Besuche der Gruppe). Ziel je Schritt:
    'td' Belohnung + Gewicht der Folgegruppe (am Fahrtende nur die Belohnung), 'mc' der Ertrag der ganzen Fahrt. Die Aktualisierungen laufen in
    Schrittfolge; der Ertrag der Fahrt ist dabei schon bekannt (dieselben Gewichte wie beim Aktualisieren am Fahrtende).
    Rückgabe (Datenmengen, Schrittweiten, Läufe, g)."""
    if verfahren not in ("td", "mc"):
        raise ValueError(verfahren)
    zaehlend = isinstance(alphas, str)
    if zaehlend and alphas != "1/n":
        raise ValueError(alphas)
    A = 1 if zaehlend else len(alphas)
    al = None if zaehlend else np.asarray(alphas, float)[:, None]
    R = len(laeufe)
    teiler = N_FAECHER // g
    ende_fach = R * g                                   # ein zusätzliches Fach, das immer 0 bleibt: der Wert hinter dem Fahrtende
    gew = np.zeros((A, R * g + 1))
    gew[:, :ende_fach] = float(w0)
    besuche = np.zeros(R * g)
    aus = np.zeros((len(episoden), A, R, g))
    fertig = fertig or abschnitte(seed, laeufe, episoden)
    for h, (S, Sn, G, je_lauf) in enumerate(fertig):
        ordnung = np.argsort(-je_lauf, kind="stable")
        sortiert = je_lauf[ordnung]
        aktive = R - np.searchsorted(sortiert[::-1], np.arange(S.shape[0]), side="right")
        b0 = ordnung * g
        jetzt = b0 + S[:, ordnung] // teiler            # (Schritte, Läufe): Gewicht des besuchten Fachs
        Sn, G = Sn[:, ordnung], G[:, ordnung]
        ziel_mc = verfahren == "mc"
        folge = None if ziel_mc else np.where(Sn >= 0, b0 + Sn // teiler, ende_fach)
        lohn = G if ziel_mc else np.where(Sn >= 0, 0.0, G)
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(S.shape[0]):
                k = aktive[t]
                j = jetzt[t, :k]
                alt = gew.take(j, axis=1)
                ziel = lohn[t, :k] if ziel_mc else gew.take(folge[t, :k], axis=1) + lohn[t, :k]
                if zaehlend:
                    besuche[j] += 1.0
                    gew[:, j] = alt + (ziel - alt) / besuche[j]
                else:
                    gew[:, j] = alt + al * (ziel - alt)
        aus[h] = gew[:, :ende_fach].reshape(A, R, g)
    return aus


def lerne_einzel(seed: int, lauf: int, g: int, verfahren: str, alpha, w0: float, episoden: int) -> np.ndarray:
    """Dieselbe Regel wie `lerne` für einen Lauf und eine Schrittweite, als einfache Python-Schleife (schnell genug für die App). Rückgabe w (g,)."""
    f = fahrten(seed, [lauf], 0, episoden)
    teiler = N_FAECHER // g
    s = (f.s // teiler).tolist()
    folge = np.where(f.s_next >= 0, f.s_next // teiler, -1).tolist()
    ertrag = f.ertrag[f.fahrt_je_schritt].tolist()
    w = [float(w0)] * g
    n = [0] * g
    mc = verfahren == "mc"
    konstant = alpha != "1/n"
    for i, j, G in zip(s, folge, ertrag):
        ziel = G if (mc or j < 0) else w[j]
        n[i] += 1
        w[i] += (alpha if konstant else 1.0 / n[i]) * (ziel - w[i])
    return np.asarray(w)
