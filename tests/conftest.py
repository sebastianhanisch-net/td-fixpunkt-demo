"""Gemeinsame Einstellungen: ein BLAS-Thread vor dem ersten numpy-Import, Suchpfad auf den Demo-Ordner und eine SplitMix64-Fassung in reinem Python (Orakel)."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

M64 = (1 << 64) - 1


def splitmix_python(seed: int, i: int) -> int:
    """SplitMix64 in reiner Python-Ganzzahlrechnung (anderer Rechenweg als die numpy-Fassung)."""
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def fahrt_python(seed: int, lauf: int, episode: int, sprung: int = 100, n: int = 1000, start: int = 499):
    """Eine Fahrt Schritt für Schritt: besuchte Fächer und Endbelohnung. Strom 30, Zähler = Episode * 8192 + Schritt, Sprung aus den oberen 32 Bit."""
    s, faecher, t = start, [], 0
    while True:
        faecher.append(s)
        z = splitmix_python(seed, (30 << 48) | (lauf << 32) | (episode * 8192 + t))
        w = ((z >> 32) * (2 * sprung)) >> 32
        s += -(w + 1) if w < sprung else w - sprung + 1
        t += 1
        if s < 0:
            return faecher, -1.0
        if s >= n:
            return faecher, 1.0


@pytest.fixture(scope="session")
def fahrten_python():
    """Die ersten 40 Fahrten der Läufe 0 und 1 mit Zufalls-Seed 5, in reinem Python gerechnet."""
    return {lauf: [fahrt_python(5, lauf, e) for e in range(40)] for lauf in (0, 1)}
