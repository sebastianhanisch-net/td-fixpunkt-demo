"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import tdf_constants as C

SCHRITT_FACH = 5          # nur jedes fünfte Fach wird gezeichnet (Gruppengrenzen liegen auf Vielfachen von 10)


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _fach(v):
    index = np.arange(0, len(v), SCHRITT_FACH)
    return (index + 1).tolist(), np.round(np.asarray(v)[index], 4).tolist()


def _linie(fig, v, name, farbe, breite=2, dash=None, row=None, col=None, legende=True):
    x, y = _fach(v)
    spur = go.Scatter(x=x, y=y, mode="lines", name=name, legendgroup=name, showlegend=legende, line=dict(color=farbe, width=breite, dash=dash, shape="hv"),
                      hovertemplate="Fach %{x}: %{y:.3f}<extra>" + name + "</extra>")
    if row is None:
        fig.add_trace(spur)
    else:
        fig.add_trace(spur, row=row, col=col)


def figur_fixpunkt(v, v_beste, v_td):
    fig = go.Figure()
    _linie(fig, v, "wahrer Wert", C.COLOR_WAHR, dash="dot")
    _linie(fig, v_beste, "beste Darstellung", C.COLOR_BESTE)
    _linie(fig, v_td, "TD-Fixpunkt", C.COLOR_TD, breite=3)
    fig.update_xaxes(title_text="Fach (1 bis 1 000)", range=[1, 1000])
    fig.update_yaxes(title_text="Wert", range=[-1.05, 1.05])
    return _base(fig)


def figur_faktor(zeilen, gewaehlt):
    """Balken: Faktor des TD-Fixpunkts über der besten Darstellung je Gruppenzahl."""
    xs = [f"{z['gruppen']} Gruppen" for z in zeilen]
    ys = [round(z["faktor"], 3) for z in zeilen]
    farben = [C.COLOR_TD if z["gruppen"] == gewaehlt else "rgba(47,107,101,0.4)" for z in zeilen]
    fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=farben, text=[f"{y:.2f}".replace(".", ",") for y in ys], textposition="outside",
                           hovertemplate="%{x}: Faktor %{y:.2f}<extra></extra>"))
    fig.add_hline(y=1.0, line=dict(color=C.COLOR_WAHR, dash="dot"))
    fig.update_yaxes(title_text="Fehler Fixpunkt ÷ beste Darstellung", range=[0, max(ys) * 1.18 + 0.2])
    return _base(fig, height=320)


def _log_x(fig, episoden):
    fig.update_xaxes(title_text="Episoden E (log. Skala)", type="log", tickmode="array", tickvals=list(episoden),
                     ticktext=[f"{e:,}".replace(",", " ") for e in episoden])


def _band(fig, episoden, mittel, se, name, farbe, dash=None):
    xs = list(episoden)
    oben = [m + s for m, s in zip(mittel, se)]
    unten = [m - s for m, s in zip(mittel, se)]
    fig.add_trace(go.Scatter(x=xs + xs[::-1], y=oben + unten[::-1], fill="toself", fillcolor=farbe, opacity=0.18, line=dict(width=0), hoverinfo="skip",
                             showlegend=False, legendgroup=name))
    fig.add_trace(go.Scatter(x=xs, y=mittel, mode="lines+markers", name=name, legendgroup=name, line=dict(color=farbe, width=3, dash=dash),
                             hovertemplate="E = %{x}: %{y:.4f}<extra>" + name + "</extra>"))


def figur_stapel(zeilen, boden_beste, boden_td, gewaehlt):
    """Fehler gegen Datenmenge für LSTD und Monte Carlo (kleinste Quadrate), mit den beiden exakten Grenzwerten als Linien."""
    es = [z["episoden"] for z in zeilen]
    fig = go.Figure()
    _band(fig, es, [z["lstd"] for z in zeilen], [z["lstd_se"] for z in zeilen], "LSTD", C.COLOR_LSTD)
    _band(fig, es, [z["lsmc"] for z in zeilen], [z["lsmc_se"] for z in zeilen], "Monte Carlo (kleinste Quadrate)", C.COLOR_LSMC)
    for y, name, farbe in ((boden_td, "Grenzwert TD (Fixpunkt)", C.COLOR_TD), (boden_beste, "Grenzwert MC (beste Darstellung)", C.COLOR_MC)):
        fig.add_trace(go.Scatter(x=[es[0], es[-1]], y=[y, y], mode="lines", name=name, line=dict(color=farbe, width=1, dash="dot"), hoverinfo="skip"))
    fig.add_vline(x=gewaehlt, line=dict(color=C.COLOR_WAHR, width=1, dash="dash"))
    _log_x(fig, es)
    hoch = max(max(z["lstd"] for z in zeilen), max(z["lsmc"] for z in zeilen))
    fig.update_yaxes(title_text="Fehler (log. Skala)", type="log", range=[float(np.log10(min(boden_beste, boden_td) * 0.7)), float(np.log10(hoch * 1.3))])
    return _base(fig, height=420)


def figur_stapel_lauf(lauf):
    fig = go.Figure()
    _linie(fig, lauf["v"], "wahrer Wert", C.COLOR_WAHR, dash="dot")
    _linie(fig, lauf["lstd"], "LSTD", C.COLOR_LSTD)
    _linie(fig, lauf["lsmc"], "Monte Carlo", C.COLOR_LSMC)
    fig.update_xaxes(title_text="Fach", range=[1, 1000])
    werte = np.concatenate([lauf["lstd"], lauf["lsmc"], lauf["v"]])
    grenze = float(max(1.05, np.abs(werte).max() * 1.05))
    fig.update_yaxes(title_text="Wert", range=[-grenze, grenze])
    return _base(fig)


def figur_schritt(zeilen):
    es = [z["episoden"] for z in zeilen]
    fig = go.Figure()
    _band(fig, es, [z["td"] for z in zeilen], [z["td_se"] for z in zeilen], "Semi-Gradient-TD", C.COLOR_TD)
    _band(fig, es, [z["mc"] for z in zeilen], [z["mc_se"] for z in zeilen], "Gradient-MC", C.COLOR_GMC)
    fig.add_trace(go.Scatter(x=es, y=[z["lstd"] for z in zeilen], mode="lines", name="LSTD (ohne Schrittweite)", line=dict(color=C.COLOR_MC, width=2, dash="dash"),
                             hovertemplate="E = %{x}: %{y:.4f}<extra>LSTD</extra>"))
    _log_x(fig, es)
    fig.update_yaxes(title_text="Fehler (log. Skala)", type="log")
    fig.update_yaxes(range=[float(np.log10(min(min(z["td"], z["mc"], z["lstd"]) for z in zeilen) * 0.8)),
                            float(np.log10(max(max(z["td"], z["mc"], z["lstd"]) for z in zeilen) * 1.3))])
    return _base(fig, height=420)


def figur_schritt_lauf(lauf, episoden):
    fig = make_subplots(rows=1, cols=len(episoden), subplot_titles=[f"nach {e} Episoden" for e in episoden], shared_yaxes=True)
    for c, e in enumerate(episoden, start=1):
        _linie(fig, lauf["v"], "wahrer Wert", C.COLOR_WAHR, dash="dot", row=1, col=c, legende=c == 1)
        _linie(fig, lauf["td"][e], "Semi-Gradient-TD", C.COLOR_TD, row=1, col=c, legende=c == 1)
        _linie(fig, lauf["mc"][e], "Gradient-MC", C.COLOR_GMC, row=1, col=c, legende=c == 1)
    alle = np.concatenate([lauf[k][e] for k in ("td", "mc") for e in episoden] + [lauf["v"]])
    grenze = float(max(1.05, np.abs(alle).max() * 1.05))
    fig.update_yaxes(range=[-grenze, grenze])
    fig.update_xaxes(title_text="Fach", range=[1, 1000])
    return _base(fig)
