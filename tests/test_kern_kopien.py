"""Die Kopien aus dem gemeinsamen Kern der Reihe sind wortgleich (Prüfsumme des Quelltextes), und SplitMix64 liefert die festen Referenzwerte.

Die Prüfsummen wurden beim Bau aus den Originalen (`fa_rng.py`, `fa_welt.py`) gebildet; in der CI gibt es die Originale nicht."""

import hashlib
import inspect
from pathlib import Path

import pytest
from conftest import splitmix_python

import tdf_rng as rng
import tdf_welt as W

ROOT = Path(__file__).resolve().parent.parent

SHA_RNG = "18f67b654f56a105ffcd357bd8de0a56ba9dbd60170c48e5ce3a8fa1c818fc63"
SHA_QUELLTEXT = {
    "Gang": "b659f4a0c7710ac910aa42ffb14dbd5c18687f40aca1ff0b4fb95af68549bf17",
    "gang": "abb088921c95737e294a865f9d99ca3cf2a5990eefc813c8a710d00a03be97cd",
    "gang_schritt": "b93974950486d4b4d39ac2b132ff3c1482372ab54b7deb8d52d70cb748705865",
    "lage": "f6bd11ae58075f4f1b0424f7c22fc2d63ef4f099c2f5b219667a2e68326c580e",
    "merkmale_gruppen": "66085e3c45670a62820f464002172bc3045ff8338d6117e1961d8ab9f09e34e0",
    "merkmale_fourier": "c7d251df96ed46b71d0c2dab1ba71e12a9e6ef5783ed90af18126ba5a13162c0",
    "merkmale_polynom": "316afca86899c411f5ca3997dd9992ae8ab4c2a5cab67df09958465219944e80",
    "beste_gewichte": "0b62ff6d105968dbfd197a7b6b76ee83bb18f6df52def1ae332d56ebb47a6a75",
    "td_fixpunkt": "f660f58c6ef6da89ec5433683296207c480ddbcf8768afacbc7213a5ea658691",
    "fehler": "7e2714d5685bdd63f2caed2b619ba8304e8e78cbd29290feb19410ed3afc71e0",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_zufallsquelle_ist_wortgleich_kopiert():
    assert _sha((ROOT / "tdf_rng.py").read_bytes().replace(b"\r\n", b"\n").decode("utf-8")) == SHA_RNG


@pytest.mark.parametrize("name", list(SHA_QUELLTEXT))
def test_wortgleiche_auszuege_aus_dem_kern(name):
    quelle = inspect.getsource(getattr(W, name)).rstrip().replace("\r\n", "\n")
    assert _sha(quelle) == SHA_QUELLTEXT[name]


def test_splitmix64_referenzwerte_und_reine_python_rechnung():
    assert tuple(int(x) for x in rng.splitmix_u64(0, [0, 1, 2])) == rng.REFERENZ_SEED0
    assert rng.REFERENZ_SEED0 == tuple(splitmix_python(0, i) for i in range(3))
    for seed in (5, 2202, 1101):
        for i in (0, 17, (30 << 48) | (3 << 32) | 8193):
            assert int(rng.splitmix_u64(seed, i)) == splitmix_python(seed, i)
