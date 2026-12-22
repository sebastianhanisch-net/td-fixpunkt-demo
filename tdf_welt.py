"""Das Vehikel: der Gang mit 1 000 Fächern (Zufallspfad nach Sutton und Barto, Beispiel 9.1), Merkmale und exakte Maßstäbe.

Die Funktionen unten sind wortgleiche Auszüge aus dem gemeinsamen Kern der Reihe (nur die hier gebrauchten); `tests/test_kern_kopien.py` prüft das per Prüfsumme.
Der Zufall ist `tdf_rng` (SplitMix64); im Auszug heißt das Modul wie im Kern `fa_rng`."""

from dataclasses import dataclass

import numpy as np

import tdf_rng as fa_rng

# Strom des Gangs (wie im Kern: über 30, getrennt von den Strömen in tdf_rng)
STROM_GANG = 30

GANG_N = 1000
GANG_SPRUNG = 100
GANG_START = 499  # Fach 500 (ab 0 gezählt)


@dataclass(frozen=True)
class Gang:
    """Zufallspfad nach Sutton und Barto, Beispiel 9.1: Sprung 1..SPRUNG nach links oder rechts, je 1/(2·SPRUNG);
    Verlassen links −1, rechts +1; gamma = 1 (in Episoden)."""
    P: np.ndarray   # (n, n) Übergänge zwischen Fächern (Zeilensumme < 1: Rest endet)
    r: np.ndarray   # (n,) erwartete Belohnung je Schritt
    v: np.ndarray   # (n,) exakter Wert
    mu: np.ndarray  # (n,) Anteil der Besuche ab GANG_START (Summe 1)

    @property
    def n(self) -> int:
        return len(self.r)


def gang(n: int = GANG_N, sprung: int = GANG_SPRUNG, start: int | None = None) -> Gang:
    start = (n - 1) // 2 if start is None else start
    P = np.zeros((n, n))
    r = np.zeros(n)
    for s in range(n):
        for j in range(1, sprung + 1):
            for t, vorzeichen in ((s - j, -1.0), (s + j, 1.0)):
                if 0 <= t < n:
                    P[s, t] += 1.0 / (2 * sprung)
                else:
                    r[s] += vorzeichen / (2 * sprung)
    v = np.linalg.solve(np.eye(n) - P, r)
    e = np.zeros(n)
    e[start] = 1.0
    d = np.linalg.solve((np.eye(n) - P).T, e)
    return Gang(P, r, v, d / d.sum())


def gang_schritt(seed: int, lauf, zaehler, s, n: int = GANG_N, sprung: int = GANG_SPRUNG):
    """Vektorisierter Schritt. Rückgabe (s_neu, belohnung, fertig); bei fertig ist s_neu = −1."""
    z = fa_rng.ganzzahl(seed, STROM_GANG, lauf, zaehler, 2 * sprung)
    delta = np.where(z < sprung, -(z + 1), z - sprung + 1)
    t = np.asarray(s) + delta
    links, rechts = t < 0, t >= n
    fertig = links | rechts
    belohnung = np.where(links, -1.0, 0.0) + np.where(rechts, 1.0, 0.0)
    return np.where(fertig, -1, t), belohnung, fertig


def lage(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) / n


def merkmale_gruppen(x, gruppen: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    idx = np.clip((x * gruppen).astype(int), 0, gruppen - 1)
    phi = np.zeros((len(x), gruppen))
    phi[np.arange(len(x)), idx] = 1.0
    return phi


def merkmale_fourier(x, ordnung: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.cos(np.pi * np.outer(x, np.arange(ordnung + 1)))


def merkmale_polynom(x, ordnung: int) -> np.ndarray:
    x = 2.0 * np.asarray(x, dtype=float) - 1.0
    return x[:, None] ** np.arange(ordnung + 1)


def beste_gewichte(phi, v, mu) -> np.ndarray:
    """Projektion: kleinster mit mu gewichteter quadratischer Fehler (auch bei abhängigen Merkmalen)."""
    w = np.sqrt(mu)
    return np.linalg.lstsq(phi * w[:, None], v * w, rcond=None)[0]


def td_fixpunkt(phi, P, r, d, gamma: float = 1.0) -> np.ndarray:
    """Lösung von A w = b mit A = Phi' D (I − gamma P) Phi (kleinste-Norm-Lösung, falls A singulär)."""
    A = phi.T @ (d[:, None] * (phi - gamma * P @ phi))
    b = phi.T @ (d * r)
    return np.linalg.lstsq(A, b, rcond=None)[0]


def fehler(phi, w, v, mu) -> float:
    """Wurzel des mit mu gewichteten mittleren quadratischen Wertfehlers."""
    return float(np.sqrt(mu @ (phi @ w - v) ** 2))
