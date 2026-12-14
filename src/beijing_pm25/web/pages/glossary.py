"""Page 5: Glosarium — Kamus Istilah Teknis Metodologi, Meteorologi, Model, & Metrik Evaluasi."""

import re
from pathlib import Path

import pandas as pd
import streamlit as st

from beijing_pm25.web.ui import render_page_header

GLOSSARY_MD_PATH: Path = Path(__file__).resolve().parents[4] / "GLOSARIUM.md"

_LATEX_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (r"$\rightarrow$", "→"),
    (r"$\approx$", "≈"),
    (r"$\le 2,5$", "≤ 2,5"),
    (r"$\mu\text{g/m}^3$", "µg/m³"),
    (r"$\ln(1 + \text{Iws})$", "ln(1 + Iws)"),
    (r"$\ln(1 + x)$", "ln(1 + x)"),
    (r"$e^y - 1$", "e^y - 1"),
    (r"$\hat{y}_t = y_{t-1}$", "ŷ_t = y_(t-1)"),
    (r"$\frac{1}{n}\sum |y_i - \hat{y}_i|$", "(1/n) Σ |y_i - ŷ_i|"),
    (r"$\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$", "√((1/n) Σ (y_i - ŷ_i)²)"),
    (r"$R^2$", "R²"),
    (
        r"$(1 - \text{MAE}_{\text{model}} / \text{MAE}_{\text{naive}}) \times 100\%$",
        "(1 - MAE_model / MAE_naive) × 100%",
    ),
    (r"$\le 150$", "≤ 150"),
    (r"$> 150\ \mu\text{g/m}^3$", "> 150 µg/m³"),
    (r"$(t-1)$", "(t-1)"),
    (r"$t$", "t"),
)


def _clean_markdown_cell(text: str) -> str:
    """Converts markdown emphasis, inline code, and LaTeX formulas into crisp plain text."""
    cleaned = text.strip().replace(r"\|", "|")
    for src, dst in _LATEX_REPLACEMENTS:
        cleaned = cleaned.replace(src, dst)
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*(.+?)\*", r"\1", cleaned)
    cleaned = cleaned.replace("`", "")
    return cleaned.strip()


@st.cache_data(show_spinner=False)
def load_glossary_df(markdown_path: str = str(GLOSSARY_MD_PATH)) -> pd.DataFrame:
    """Parses all category tables from ``GLOSARIUM.md`` into a single DataFrame."""
    path = Path(markdown_path)
    columns = ["Kategori", "Istilah", "Kepanjangan / Konteks", "Maksud / Pengertian", "Peran di Proyek"]
    if not path.exists():
        return pd.DataFrame(columns=columns)

    rows: list[tuple[str, str, str, str, str]] = []
    current_category = "Umum"

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            heading = _clean_markdown_cell(line.removeprefix("## "))
            current_category = re.sub(r"^\d+\.\s*", "", heading)
            continue

        if not (line.startswith("|") and line.endswith("|")):
            continue

        cells = [part.strip() for part in re.split(r"(?<!\\)\|", line[1:-1])]
        if len(cells) < 4:
            continue

        # Skip markdown header and separator rows
        if cells[0] == "Istilah" or all(set(cell) <= {":", "-", " "} for cell in cells):
            continue

        rows.append(
            (
                current_category,
                _clean_markdown_cell(cells[0]),
                _clean_markdown_cell(cells[1]),
                _clean_markdown_cell(cells[2]),
                _clean_markdown_cell(cells[3]),
            )
        )

    return pd.DataFrame(rows, columns=columns)


def render_glossary_page() -> None:
    """Renders the searchable, filterable Glossary table page."""
    render_page_header(
        title="Glosarium",
        subtitle="Daftar istilah metodologi, meteorologi, model, dan metrik evaluasi pada proyek PM2.5 Beijing.",
    )

    glossary_df = load_glossary_df()
    if glossary_df.empty:
        st.warning("Berkas GLOSARIUM.md tidak ditemukan atau tidak memuat tabel istilah.")
        return

    categories = ["Semua Kategori", *glossary_df["Kategori"].drop_duplicates().tolist()]

    col_search, col_cat = st.columns([1.4, 1.0])
    with col_search:
        query = st.text_input(
            "Cari istilah atau penjelasan",
            placeholder="Contoh: MAE, TimesFM, DEWP, Zero Data Leakage...",
        )
    with col_cat:
        selected_category = st.selectbox("Filter Kategori", options=categories, index=0)

    filtered = glossary_df
    if selected_category != "Semua Kategori":
        filtered = filtered[filtered["Kategori"] == selected_category]

    q_norm = query.strip().lower()
    if q_norm:
        mask = filtered.apply(lambda col: col.astype(str).str.lower().str.contains(q_norm, regex=False, na=False)).any(
            axis=1
        )
        filtered = filtered[mask]

    st.caption(f"Menampilkan {len(filtered)} dari {len(glossary_df)} istilah.")

    if filtered.empty:
        st.warning("Tidak ada istilah yang cocok dengan kata kunci atau kategori yang dipilih.")
        return

    display_df = filtered if selected_category == "Semua Kategori" else filtered.drop(columns=["Kategori"])

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        height=580 if len(display_df) > 14 else "auto",
        column_config={
            "Kategori": st.column_config.TextColumn("Kategori", width="medium"),
            "Istilah": st.column_config.TextColumn("Istilah", width="medium"),
            "Kepanjangan / Konteks": st.column_config.TextColumn("Kepanjangan / Konteks", width="medium"),
            "Maksud / Pengertian": st.column_config.TextColumn("Maksud / Pengertian", width="large"),
            "Peran di Proyek": st.column_config.TextColumn("Peran di Proyek", width="large"),
        },
    )
