"""Erzeugt die vorgerechnete Messung `tdf_messung.json` (Experimente 2 und 3).

    python tools/erzeuge_messung.py            # alles neu rechnen und schreiben (mehrere Minuten)
    python tools/erzeuge_messung.py --check    # alles neu rechnen und mit der Datei vergleichen (Toleranz 1e-6)
    python tools/erzeuge_messung.py --teil stapel    # nur LSTD/LSMC (Experiment 2) neu rechnen und in der Datei ersetzen; mit --check nur diesen Teil vergleichen

Zufall ist SplitMix64 (tdf_rng), die Datei ist damit bis auf Rundung des linearen Gleichungslösers reproduzierbar."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tdf_constants as C  # noqa: E402
import tdf_td as T  # noqa: E402
import tdf_welt as W  # noqa: E402

DATEI = ROOT / "tdf_messung.json"
RIDGE_PROBE = (0.01, 0.1, 1.0)   # zur Einordnung, wie sehr die Ergebnisse an der festen Ridge hängen


def _kurz(x):
    return [round(float(v), 8) for v in x]


def _se(x, achse=0):
    return x.std(axis=achse, ddof=1) / np.sqrt(x.shape[achse])


def _paar(a, b):
    """Gepaarter Unterschied a - b über die Läufe (Achse 0): Mittel und Standardfehler."""
    d = a - b
    return {"mittel": _kurz(d.mean(axis=0)), "se": _kurz(_se(d))}


def messe_stapel(gang) -> dict:
    """LSTD und LSMC auf denselben Fahrten, Zufalls-Seed C.SEED_MESSEN, C.LAEUFE Läufe."""
    t0 = time.time()
    st = T.statistik(C.SEED_MESSEN, range(C.LAEUFE), C.E_STAPEL)
    print(f"  Fahrten und Statistik: {time.time() - t0:.1f} s", flush=True)
    start = float(np.sqrt(gang.mu @ gang.v ** 2))
    aus = {"episoden": list(C.E_STAPEL), "fehler_start_0": round(start, 8), "gruppen": {}}
    for g in C.GRUPPEN:
        s = st.zusammengefasst(g)
        lstd = T.fehler_je_lauf(T.lstd(s, C.RIDGE), gang)
        lsmc = T.fehler_je_lauf(T.lsmc(s, C.RIDGE), gang)
        zelle = {
            "lstd": {"mittel": _kurz(lstd.mean(axis=0)), "se": _kurz(_se(lstd))},
            "lsmc": {"mittel": _kurz(lsmc.mean(axis=0)), "se": _kurz(_se(lsmc))},
            "lstd_minus_lsmc": _paar(lstd, lsmc),
            "anteil_singulaer_ohne_ridge": _kurz(T.anteil_singulaer(s)),
            "lstd_anteil_schlechter_als_start": _kurz((lstd > start).mean(axis=0)),
            "ridge_probe": {},
        }
        for lam in RIDGE_PROBE:
            a = T.fehler_je_lauf(T.lstd(s, lam), gang)
            b = T.fehler_je_lauf(T.lsmc(s, lam), gang)
            zelle["ridge_probe"][str(lam)] = {"lstd": _kurz(a.mean(axis=0)), "lsmc": _kurz(b.mean(axis=0)), "lstd_minus_lsmc": _paar(a, b)}
        aus["gruppen"][str(g)] = zelle
        print(f"  Gruppen {g} fertig: {time.time() - t0:.1f} s", flush=True)
    return aus


def messe_schritt(gang) -> dict:
    """Semi-Gradient-TD und Gradient-MC: konstante Schrittweite je Zelle auf C.SEED_ABSTIMMEN gewählt, gemessen auf C.SEED_MESSEN; dazu 1/n."""
    t0 = time.time()
    E = list(C.E_SCHRITT)
    fahrten_ab = T.abschnitte(C.SEED_ABSTIMMEN, range(C.LAEUFE_ABSTIMMEN), E)
    fahrten_me = T.abschnitte(C.SEED_MESSEN, range(C.LAEUFE), E)
    print(f"  Fahrten: {time.time() - t0:.1f} s", flush=True)
    aus = {"episoden": E, "gitter": list(C.ALPHA_GITTER), "zellen": {}}
    gitter = np.asarray(C.ALPHA_GITTER)
    for g in C.GRUPPEN:
        for w0 in C.STARTWERTE:
            je = {}
            for modus in C.SCHRITTWEITEN:
                zelle, roh = {}, {}
                for verfahren in ("td", "mc"):
                    if modus == "konstant":
                        W_ab = T.lerne(C.SEED_ABSTIMMEN, range(C.LAEUFE_ABSTIMMEN), g, verfahren, C.ALPHA_GITTER, w0, E, fertig=fahrten_ab)
                        err = T.fehler_je_lauf(W_ab, gang)                          # (H, A, R)
                        mittel = np.where(np.isfinite(err), err, np.inf).mean(axis=2)
                        wahl = mittel.argmin(axis=1)                                 # bei Gleichstand die kleinere Schrittweite
                        eigene = sorted(set(int(i) for i in wahl))
                        W_me = T.lerne(C.SEED_MESSEN, range(C.LAEUFE), g, verfahren, gitter[eigene].tolist(), w0, E, fertig=fahrten_me)
                        e = T.fehler_je_lauf(W_me, gang)                            # (H, A', R)
                        gewaehlt = np.stack([e[h, eigene.index(int(wahl[h]))] for h in range(len(E))], axis=1)   # (R, H)
                        zelle[verfahren] = {"alpha": [float(gitter[i]) for i in wahl],
                                            "am_rand": [bool(i in (0, len(gitter) - 1)) for i in wahl]}
                    else:
                        W_me = T.lerne(C.SEED_MESSEN, range(C.LAEUFE), g, verfahren, "1/n", w0, E, fertig=fahrten_me)
                        gewaehlt = T.fehler_je_lauf(W_me, gang)[:, 0].T              # (R, H)
                        zelle[verfahren] = {}
                    roh[verfahren] = gewaehlt
                    zelle[verfahren].update(mittel=_kurz(gewaehlt.mean(axis=0)), se=_kurz(_se(gewaehlt)))
                zelle["td_minus_mc"] = _paar(roh["td"], roh["mc"])
                je[modus] = zelle
                print(f"  Gruppen {g}, Start {w0}, {modus}: {time.time() - t0:.1f} s", flush=True)
            aus["zellen"][f"{g}|{w0}"] = je
    return aus


TEILE = {"stapel": messe_stapel, "schritt": messe_schritt}


def meta() -> dict:
    return {"seed_abstimmen": C.SEED_ABSTIMMEN, "seed_messen": C.SEED_MESSEN, "laeufe": C.LAEUFE, "laeufe_abstimmen": C.LAEUFE_ABSTIMMEN,
            "ridge": C.RIDGE, "sprung": C.SPRUNG_LERNEN, "faecher": W.GANG_N, "start_fach": W.GANG_START + 1}


def rechne(teile=tuple(TEILE)) -> dict:
    gang = W.gang()
    return {"meta": meta(), **{name: TEILE[name](gang) for name in teile}}


def vergleiche(neu, alt, pfad="", toleranz=1e-6) -> list:
    if isinstance(alt, dict):
        if not isinstance(neu, dict) or set(neu) != set(alt):
            return [f"{pfad}: Schlüssel verschieden"]
        return [f for k in alt for f in vergleiche(neu[k], alt[k], f"{pfad}/{k}", toleranz)]
    if isinstance(alt, list):
        if not isinstance(neu, list) or len(neu) != len(alt):
            return [f"{pfad}: Länge verschieden"]
        return [f for i, (a, b) in enumerate(zip(neu, alt)) for f in vergleiche(a, b, f"{pfad}[{i}]", toleranz)]
    if isinstance(alt, float):
        return [] if abs(neu - alt) <= toleranz * max(1.0, abs(alt)) else [f"{pfad}: {neu} statt {alt}"]
    return [] if neu == alt else [f"{pfad}: {neu} statt {alt}"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="neu rechnen und mit der Datei vergleichen, nichts schreiben")
    ap.add_argument("--teil", choices=list(TEILE), help="nur diesen Teil rechnen (ersetzt ihn in der Datei)")
    args = ap.parse_args()
    t0 = time.time()
    teile = (args.teil,) if args.teil else tuple(TEILE)
    neu = rechne(teile)
    print(f"gerechnet in {time.time() - t0:.0f} s", flush=True)
    if args.check:
        alt = json.loads(DATEI.read_text(encoding="utf-8"))
        abweichungen = vergleiche(neu, {name: alt[name] for name in neu})
        for a in abweichungen[:20]:
            print(a)
        print(f"GESAMT: {len(abweichungen)} Abweichungen")
        return 1 if abweichungen else 0
    if args.teil:
        neu = {**json.loads(DATEI.read_text(encoding="utf-8")), **neu}
    DATEI.write_bytes(json.dumps(neu, ensure_ascii=False, indent=1).encode("utf-8"))
    print(f"geschrieben: {DATEI}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
