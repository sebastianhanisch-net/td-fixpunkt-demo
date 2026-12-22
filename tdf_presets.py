"""Permalink (Werte werden auf die erlaubten Optionen begrenzt), Voreinstellungen und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler außer dem Zufalls-Seed sind Auswahlen aus festen Optionen: die Messung ist für genau diese Werte vorgerechnet."""

import random
from dataclasses import dataclass

import streamlit as st

import tdf_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    options: tuple | None = None     # erlaubte Werte (Auswahl); None: ganze Zahl zwischen lo und hi
    lo: int | None = None
    hi: int | None = None


SETTING_SPECS = {
    "gruppen_wahl": SettingSpec("gruppen", int, 10, options=C.GRUPPEN),
    "sprung_wahl": SettingSpec("sprung", int, 100, options=C.SPRUENGE),
    "gewicht_wahl": SettingSpec("gewicht", str, "besuche", options=C.GEWICHTE),
    "episoden_wahl": SettingSpec("episoden", int, 100, options=C.E_REGLER),
    "schritt_wahl": SettingSpec("schritt", str, "konstant", options=C.SCHRITTWEITEN),
    "startwert_wahl": SettingSpec("start", float, 0.0, options=C.STARTWERTE),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, lo=0, hi=C.SEED_MAX),
}
PRESET_KEYS = {"gruppen": "gruppen_wahl", "sprung": "sprung_wahl", "gewicht": "gewicht_wahl", "episoden": "episoden_wahl", "schritt": "schritt_wahl",
               "startwert": "startwert_wahl", "seed": "seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def begrenze(spec: SettingSpec, value):
    """Wert auf die erlaubten Optionen (bzw. den Zahlenbereich) beschränken; ungültige Werte: None."""
    if spec.options is not None:
        if spec.caster is float:
            return next((o for o in spec.options if abs(o - value) < 1e-9), None)
        return value if value in spec.options else None
    return min(spec.hi, max(spec.lo, value))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die erlaubten Optionen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = begrenze(spec, spec.caster(qp[spec.url_param]))
            except (ValueError, TypeError):
                continue
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos: jeder Regler aus SETTING_SPECS wird verglichen)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispiel laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
