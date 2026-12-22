"""Kennzahlen und Verdikte. Die `verdict_*`-Funktionen sind rein: sie bekommen Zahlen und liefern (Art, Text); die App ruft st.<Art>(Text)."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import tdf_constants as C
import tdf_td as T
import tdf_welt as W

MESSDATEI = Path(__file__).resolve().parent / "tdf_messung.json"


def komma(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma; -0 wird zu 0."""
    text = f"{x:.{stellen}f}"
    if text.startswith("-") and float(text) == 0.0:
        text = text[1:]
    return text.replace(".", ",")


def mit_vorzeichen(x: float, stellen: int = 3) -> str:
    text = komma(x, stellen)
    return text if text.startswith("-") or float(text.replace(",", ".")) == 0.0 else "+" + text


def tausender(n: int) -> str:
    """1000 -> '1 000' (mit normalem Leerzeichen)."""
    return f"{n:,}".replace(",", " ")


def aufzaehlung(episoden) -> str:
    """[1, 3, 10] -> '1, 3 und 10'."""
    worte = [tausender(e) for e in episoden]
    return worte[0] if len(worte) == 1 else ", ".join(worte[:-1]) + " und " + worte[-1]


# ---------------------------------------------------------------- exakt

@lru_cache(maxsize=8)
def gang(sprung: int = C.SPRUNG_LERNEN, start_fach: int = 500) -> W.Gang:
    return W.gang(W.GANG_N, sprung, start=start_fach - 1)


def besuche_ab(sprung: int, start_fach: int) -> np.ndarray:
    """Anteil der Besuche je Fach bei Start in `start_fach`. Die Übergangsmatrix hängt nicht am Start, deshalb wird die vorhandene genutzt."""
    P = gang(sprung).P
    e = np.zeros(len(P))
    e[start_fach - 1] = 1.0
    d = np.linalg.solve((np.eye(len(P)) - P).T, e)
    return d / d.sum()


@lru_cache(maxsize=64)
def verteilung(gewicht: str, sprung: int) -> np.ndarray:
    if gewicht == "fach100":
        return besuche_ab(sprung, 100)
    return T.gewichtung(gewicht, gang(sprung))


def merkmale(art: str, zahl: int) -> np.ndarray:
    x = W.lage(W.GANG_N)
    if art == "Gruppen":
        return W.merkmale_gruppen(x, zahl)
    if art == "Fourier":
        return W.merkmale_fourier(x, zahl)
    if art == "Polynom":
        return W.merkmale_polynom(x, zahl)
    raise ValueError(art)


@lru_cache(maxsize=256)
def loesung(art: str, zahl: int, sprung: int, gewicht: str) -> T.Loesung:
    return T.loese_exakt(merkmale(art, zahl), gang(sprung), verteilung(gewicht, sprung))


def tabelle_gruppen(sprung: int, gewicht: str) -> list:
    """Je Gruppenzahl: Fehler der besten Darstellung, Fehler des TD-Fixpunkts, Faktor."""
    zeilen = []
    for g in C.GRUPPEN:
        lo = loesung("Gruppen", g, sprung, gewicht)
        zeilen.append({"gruppen": g, "beste": lo.fehler_beste, "td": lo.fehler_td, "faktor": lo.faktor})
    return zeilen


def tabelle_andere(sprung: int, gewicht: str) -> list:
    zeilen = []
    for art, ordnung in C.ANDERE_MERKMALE:
        lo = loesung(art, ordnung, sprung, gewicht)
        zeilen.append({"art": art, "ordnung": ordnung, "gewichte": ordnung + 1, "beste": lo.fehler_beste, "td": lo.fehler_td, "faktor": lo.faktor})
    return zeilen


def verdict_abstand(faktor: float, fehler_beste: float, fehler_td: float, gruppen: int, sprung: int, gewicht: str) -> tuple:
    """Verdikt zu Experiment 1 (Kernfrage)."""
    bedingung = f"{gruppen} Gruppen, Sprungweite {sprung}, {C.GEWICHT_KURZ[gewicht]}"
    zahlen = (f"Fehler {komma(fehler_td, 4)} gegen {komma(fehler_beste, 4)} (Wurzel des mittleren quadratischen Fehlers, gewichtet wie die Aktualisierungen; {bedingung})")
    if faktor >= C.FAKTOR_DEUTLICH:
        return "warning", (f"**Nein.** Der TD-Fixpunkt liegt um das **{komma(faktor, 2)}-Fache** über der besten Darstellung: {zahlen}. "
                           "Dorthin läuft die erwartete Aktualisierung; mehr Daten ändern an diesem Ziel nichts.")
    if faktor >= C.FAKTOR_KEIN:
        return "info", (f"**Nein, aber der Abstand ist klein.** Faktor {komma(faktor, 2)}: {zahlen}.")
    return "success", (f"**Fast.** Kein nennenswerter Abstand: Faktor {komma(faktor, 2)}: {zahlen}.")


# ---------------------------------------------------------------- vorgerechnete Messung

@lru_cache(maxsize=1)
def messung() -> dict:
    return json.loads(MESSDATEI.read_text(encoding="utf-8"))


def urteil(mittel: float, se: float, erster: str, zweiter: str) -> str:
    """Gepaarter Unterschied erster minus zweiter: negativ heißt, der erste hat den kleineren Fehler. 'offen' bei |z| <= 2."""
    if abs(mittel) <= C.SCHWELLE_Z * se:
        return "offen"
    return erster if mittel < 0 else zweiter


def stapel_zeilen(daten: dict, gruppen: int) -> list:
    """Je Datenmenge: Fehler LSTD und LSMC (Mittel und Standardfehler), gepaarter Unterschied und Urteil."""
    s = daten["stapel"]
    z = s["gruppen"][str(gruppen)]
    aus = []
    for i, e in enumerate(s["episoden"]):
        d, se = z["lstd_minus_lsmc"]["mittel"][i], z["lstd_minus_lsmc"]["se"][i]
        aus.append({"episoden": e, "lstd": z["lstd"]["mittel"][i], "lsmc": z["lsmc"]["mittel"][i], "lstd_se": z["lstd"]["se"][i], "lsmc_se": z["lsmc"]["se"][i],
                    "d": d, "se": se, "urteil": urteil(d, se, "LSTD", "Monte Carlo"), "singulaer": z["anteil_singulaer_ohne_ridge"][i],
                    "schlechter_als_start": z["lstd_anteil_schlechter_als_start"][i]})
    return aus


def fenster_satz(zeilen: list, erster: str, zweiter: str) -> str:
    """Zählt über alle Datenmengen, wer klar vorn liegt."""
    teile = []
    for wer in (erster, zweiter):
        es = [z["episoden"] for z in zeilen if z["urteil"] == wer]
        teile.append(f"{wer} klar vorn bei E = {aufzaehlung(es)}" if es else f"{wer} nirgends klar vorn")
    es = [z["episoden"] for z in zeilen if z["urteil"] == "offen"]
    if es:
        teile.append(f"offen bei E = {aufzaehlung(es)}")
    return "; ".join(teile)


def verdict_tempo(zeile: dict, zeilen: list, gruppen: int) -> tuple:
    """Verdikt zu Experiment 2 für die gewählte Datenmenge."""
    e, d, se = zeile["episoden"], zeile["d"], zeile["se"]
    fenster = f"Alle gemessenen Datenmengen bis {tausender(zeilen[-1]['episoden'])} Episoden: {fenster_satz(zeilen, 'LSTD', 'Monte Carlo')}."
    kopf = f"{gruppen} Gruppen, Sprungweite {C.SPRUNG_LERNEN}, {tausender(e)} Episoden, {C.LAEUFE} Läufe"
    paar = f"gepaarter Unterschied LSTD minus Monte Carlo {mit_vorzeichen(d, 4)} ± {komma(se, 4)}"
    if zeile["urteil"] == "offen":
        return "info", f"**Offen** ({kopf}): {paar}, nicht größer als zwei Standardfehler. {fenster}"
    if zeile["urteil"] == "LSTD":
        return "success", f"**LSTD liegt vorn** ({kopf}): {paar}. {fenster}"
    return "warning", f"**Monte Carlo liegt vorn** ({kopf}): {paar}. {fenster}"


def schritt_zeilen(daten: dict, gruppen: int, startwert: float, modus: str) -> list:
    """Je Datenmenge: Fehler Semi-Gradient-TD und Gradient-MC (Mittel, Standardfehler), gepaarter Unterschied, Urteil, gewählte Schrittweiten."""
    s = daten["schritt"]
    z = s["zellen"][f"{gruppen}|{startwert}"][modus]
    stapel = {x["episoden"]: x for x in stapel_zeilen(daten, gruppen)}
    aus = []
    for i, e in enumerate(s["episoden"]):
        d, se = z["td_minus_mc"]["mittel"][i], z["td_minus_mc"]["se"][i]
        aus.append({"episoden": e, "td": z["td"]["mittel"][i], "mc": z["mc"]["mittel"][i], "td_se": z["td"]["se"][i], "mc_se": z["mc"]["se"][i],
                    "d": d, "se": se, "urteil": urteil(d, se, "Semi-Gradient-TD", "Gradient-MC"), "lstd": stapel[e]["lstd"],
                    "alpha_td": z["td"]["alpha"][i] if "alpha" in z["td"] else None, "alpha_mc": z["mc"]["alpha"][i] if "alpha" in z["mc"] else None})
    return aus


def verdict_schritt(zeilen: list, gruppen: int, startwert: float, modus: str) -> tuple:
    """Verdikt zu Experiment 3: über alle Datenmengen gezählt, mit der Falle Startwert."""
    mc_vorn = [z["episoden"] for z in zeilen if z["urteil"] == "Gradient-MC"]
    td_vorn = [z["episoden"] for z in zeilen if z["urteil"] == "Semi-Gradient-TD"]
    bedingung = (f"{gruppen} Gruppen, Sprungweite {C.SPRUNG_LERNEN}, Startwert {komma(startwert, 1)}, Schrittweite {C.SCHRITT_NAMEN[modus]}, {C.LAEUFE} Läufe")
    satz = fenster_satz(zeilen, "Semi-Gradient-TD", "Gradient-MC")
    if startwert != 0.0 and mc_vorn:
        kopf = "**Der Startwert kostet TD Vorsprung.**" if td_vorn else "**Mit diesem Startwert liegt Gradient-MC vorn.**"
        return "warning", f"{kopf} {bedingung}: {satz}."
    if not mc_vorn and td_vorn:
        return "success", f"**Semi-Gradient-TD ist bei keiner gemessenen Datenmenge klar hinter Gradient-MC.** {bedingung}: {satz}."
    if mc_vorn and td_vorn:
        return "info", f"**Es wechselt.** {bedingung}: {satz}."
    if mc_vorn:
        return "warning", f"**Gradient-MC liegt vorn, TD nirgends.** {bedingung}: {satz}."
    return "info", f"**Kein klarer Unterschied.** {bedingung}: {satz}."


# ---------------------------------------------------------------- Einzelläufe (live)

def einzellauf_stapel(gruppen: int, episoden: int, seed: int) -> dict:
    """LSTD und LSMC auf denselben Fahrten eines Laufs."""
    g = gang(C.SPRUNG_LERNEN)
    st = T.statistik(seed, [0], (episoden,)).zusammengefasst(gruppen)
    w_td, w_mc = T.lstd(st, C.RIDGE)[0, 0], T.lsmc(st, C.RIDGE)[0, 0]
    index = T.gruppe_je_fach(gruppen)
    return {"v": g.v, "lstd": w_td[index], "lsmc": w_mc[index], "fehler_lstd": float(T.fehler_je_lauf(w_td, g)), "fehler_lsmc": float(T.fehler_je_lauf(w_mc, g)),
            "besuche": st.n[0, 0]}


def einzellauf_schritt(gruppen: int, modus: str, startwert: float, seed: int, alphas: dict) -> dict:
    """Ein Lauf beider Lerner mit Schrittweite: Werte nach den festen Episodenzahlen C.E_LIVE_SCHRITT; `alphas[E] = (alpha_td, alpha_mc)` (bei 1/n ungenutzt)."""
    g = gang(C.SPRUNG_LERNEN)
    index = T.gruppe_je_fach(gruppen)
    aus = {"v": g.v, "td": {}, "mc": {}, "fehler": {}}
    for e in C.E_LIVE_SCHRITT:
        for k, verfahren in enumerate(("td", "mc")):
            alpha = "1/n" if modus == "1/n" else alphas[e][k]
            w = T.lerne_einzel(seed, 0, gruppen, verfahren, alpha, startwert, e)
            aus[verfahren][e] = w[index]
            aus["fehler"][verfahren, e] = float(T.fehler_je_lauf(w, g))
    return aus
