"""Page 5: Glosarium — Kamus Istilah Teknis Metodologi, Meteorologi, Model, & Metrik Evaluasi."""

import re
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from beijing_pm25.web.ui import render_html_block, render_page_header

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


def _highlight_text(text: str, query: str) -> str:
    """Escapes HTML and wraps case-insensitive query matches with ``<mark>``."""
    if not query:
        return escape(text)
    pattern = re.compile(f"({re.escape(query)})", flags=re.IGNORECASE)
    parts = pattern.split(text)
    return "".join(
        f'<mark class="lg-gl-mark">{escape(part)}</mark>' if idx % 2 == 1 else escape(part)
        for idx, part in enumerate(parts)
        if part
    )


def build_category_table_html(
    category: str,
    category_index: int,
    rows_df: pd.DataFrame,
    query: str = "",
) -> str:
    """Builds a responsive, full-text-wrapping HTML table with the category banner as its top row."""
    cat_id = f"lg-glossary-cat-{category_index:02d}"
    num_badge = f"{category_index:02d}"
    term_count = len(rows_df)

    body_rows: list[str] = []
    for row in rows_df.itertuples(index=False):
        term_html = _highlight_text(str(row[1]), query)
        ctx_html = _highlight_text(str(row[2]), query)
        def_html = _highlight_text(str(row[3]), query)
        role_html = _highlight_text(str(row[4]), query)
        body_rows.append(
            f"""
            <tr>
                <th scope="row" class="lg-gl-term">{term_html}</th>
                <td class="lg-gl-ctx">{ctx_html}</td>
                <td class="lg-gl-def">{def_html}</td>
                <td class="lg-gl-role">{role_html}</td>
            </tr>
            """
        )

    return f"""
    <div class="lg-glossary-wrap" tabindex="0" role="region" aria-labelledby="{cat_id}">
        <table class="lg-glossary-table">
            <colgroup>
                <col class="lg-gl-col-term">
                <col class="lg-gl-col-ctx">
                <col class="lg-gl-col-def">
                <col class="lg-gl-col-role">
            </colgroup>
            <thead>
                <tr class="lg-glossary-cat-row">
                    <th id="{cat_id}" colspan="4" scope="colgroup">
                        <div class="lg-glossary-cat-bar">
                            <span class="lg-glossary-cat-left">
                                <span class="lg-glossary-cat-num">{num_badge}</span>
                                <span class="lg-glossary-cat-title">{escape(category)}</span>
                            </span>
                            <span class="lg-glossary-cat-count">{term_count} istilah</span>
                        </div>
                    </th>
                </tr>
                <tr class="lg-glossary-head-row">
                    <th scope="col">Istilah</th>
                    <th scope="col">Kepanjangan / Konteks</th>
                    <th scope="col">Maksud / Pengertian</th>
                    <th scope="col">Peran di Proyek</th>
                </tr>
            </thead>
            <tbody>
                {"".join(body_rows)}
            </tbody>
        </table>
    </div>
    """


def render_glossary_page() -> None:
    """Renders the searchable, filterable Glossary page grouped by category tables."""
    render_page_header(
        title="Glosarium",
        subtitle="Daftar istilah metodologi, meteorologi, model, dan metrik evaluasi pada proyek PM2.5 Beijing.",
    )

    glossary_df = load_glossary_df()
    if glossary_df.empty:
        st.warning("Berkas GLOSARIUM.md tidak ditemukan atau tidak memuat tabel istilah.")
        return

    ordered_categories = glossary_df["Kategori"].drop_duplicates().tolist()
    category_numbers = {cat: idx for idx, cat in enumerate(ordered_categories, start=1)}
    categories = ["Semua Kategori", *ordered_categories]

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

    q_raw = query.strip()
    q_norm = q_raw.lower()
    if q_norm:
        mask = filtered.apply(lambda col: col.astype(str).str.lower().str.contains(q_norm, regex=False, na=False)).any(
            axis=1
        )
        filtered = filtered[mask]

    if filtered.empty:
        st.caption(f"Menampilkan 0 dari {len(glossary_df)} istilah.")
        st.warning("Tidak ada istilah yang cocok dengan kata kunci atau kategori yang dipilih.")
        return

    matched_categories = [cat for cat in ordered_categories if cat in set(filtered["Kategori"].tolist())]
    st.caption(
        f"Menampilkan {len(filtered)} dari {len(glossary_df)} istilah dalam {len(matched_categories)} tabel kategori."
    )

    for category in matched_categories:
        cat_df = filtered[filtered["Kategori"] == category]
        render_html_block(
            build_category_table_html(
                category=category,
                category_index=category_numbers[category],
                rows_df=cat_df,
                query=q_raw,
            )
        )
