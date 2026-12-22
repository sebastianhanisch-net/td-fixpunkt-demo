"""PDF-Zusammenfassung der aktuellen Einstellung (fpdf2). Die Kernschriften kennen nur Latin-1: Sonderzeichen werden ersetzt."""

from fpdf import FPDF

ERSATZ = {"–": "-", "—": "-", "„": '"', "“": '"', "”": '"', "’": "'", "≤": "<=", "≥": ">=", "→": "->", "γ": "gamma", "λ": "lambda", "α": "alpha", "Φ": "Phi", "**": ""}


def sauber(text: str) -> str:
    for alt, neu in ERSATZ.items():
        text = text.replace(alt, neu)
    return text.encode("latin-1", "replace").decode("latin-1")


def bericht(titel: str, einstellungen: list, tabelle: list, verdikte: list) -> bytes:
    """einstellungen: [(Name, Wert)]; tabelle: [[Zellen ...]] (erste Zeile Kopf); verdikte: [(Überschrift, Text)]."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", "B", 16)
    pdf.multi_cell(0, 9, sauber(titel), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("helvetica", "", 10)
    for name, wert in einstellungen:
        pdf.multi_cell(0, 5.5, sauber(f"{name}: {wert}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("helvetica", "", 9)
    with pdf.table(first_row_as_headings=True, width=180) as t:
        for zeile in tabelle:
            reihe = t.row()
            for zelle in zeile:
                reihe.cell(sauber(str(zelle)))
    for kopf, text in verdikte:
        pdf.ln(3)
        pdf.set_font("helvetica", "B", 11)
        pdf.multi_cell(0, 6, sauber(kopf), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("helvetica", "", 10)
        pdf.multi_cell(0, 5.5, sauber(text), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("helvetica", "", 8)
    pdf.multi_cell(0, 4.5, sauber("Sebastian Hanisch - Operations Research und Machine Learning, sebastianhanisch.net"), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
