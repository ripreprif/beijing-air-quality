"""Liquid Glass UI design system, US EPA Air Quality badges, and reusable Streamlit components."""

from dataclasses import dataclass
from html import escape
from pathlib import Path

import streamlit as st

IQAIR_GUIDE_IMAGE_PATH: Path = Path(__file__).resolve().parent / "assets" / "iqair_us_china_pm25_guide.jpg"


@dataclass(frozen=True)
class EpaBadgeInfo:
    """Visual and health-advisory metadata for a US EPA PM2.5 category."""

    level_code: str
    category: str
    short_label: str
    range_text: str
    color: str
    accent_color: str
    bg_color: str
    border_color: str
    tint_rgba: str
    border_rgba: str
    summary_advice: str
    health_advice: str
    policy_action: str


EPA_TIERS: list[tuple[float, EpaBadgeInfo]] = [
    (
        9.0,
        EpaBadgeInfo(
            level_code="Level 1",
            category="1. Baik",
            short_label="Baik",
            range_text="0 – 9.0 µg/m³",
            color="#065f46",
            accent_color="#059669",
            bg_color="#ecfdf5",
            border_color="#10b981",
            tint_rgba="rgba(16, 185, 129, 0.10)",
            border_rgba="rgba(5, 150, 105, 0.34)",
            summary_advice="Udara sangat bersih; aman untuk seluruh aktivitas luar ruangan.",
            health_advice="Kualitas udara sangat bersih dan aman. Aktivitas luar ruangan dapat dilakukan secara bebas.",
            policy_action="Pemantauan rutin normal; tidak diperlukan peringatan dini.",
        ),
    ),
    (
        35.4,
        EpaBadgeInfo(
            level_code="Level 2",
            category="2. Sedang",
            short_label="Sedang",
            range_text="9.1 – 35.4 µg/m³",
            color="#713f12",
            accent_color="#ca8a04",
            bg_color="#fefce8",
            border_color="#eab308",
            tint_rgba="rgba(234, 179, 8, 0.11)",
            border_rgba="rgba(202, 138, 4, 0.36)",
            summary_advice="Dapat diterima; individu sangat sensitif disarankan membatasi aktivitas berat.",
            health_advice="Kualitas udara dapat diterima. Individu yang sangat sensitif disarankan membatasi aktivitas fisik berat berkepanjangan.",
            policy_action="Status normal terkendali; informasikan prakiraan harian pada kanal publik.",
        ),
    ),
    (
        55.4,
        EpaBadgeInfo(
            level_code="Level 3",
            category="3. Tidak Sehat (Sensitif)",
            short_label="Tidak Sehat bagi Kelompok Sensitif",
            range_text="35.5 – 55.4 µg/m³",
            color="#9a3412",
            accent_color="#ea580c",
            bg_color="#fff7ed",
            border_color="#f97316",
            tint_rgba="rgba(249, 115, 22, 0.11)",
            border_rgba="rgba(234, 88, 12, 0.36)",
            summary_advice="Anak-anak, lansia, dan penderita asma sebaiknya mengurangi aktivitas luar ruang.",
            health_advice="Anak-anak, lansia, serta penderita asma/jantung sebaiknya mengurangi durasi aktivitas berat di luar ruangan.",
            policy_action="Siaga awal bagi fasilitas kesehatan, sekolah, dan kelompok rentan.",
        ),
    ),
    (
        125.4,
        EpaBadgeInfo(
            level_code="Level 4",
            category="4. Tidak Sehat",
            short_label="Tidak Sehat",
            range_text="55.5 – 125.4 µg/m³",
            color="#991b1b",
            accent_color="#dc2626",
            bg_color="#fef2f2",
            border_color="#ef4444",
            tint_rgba="rgba(239, 68, 68, 0.10)",
            border_rgba="rgba(220, 38, 38, 0.34)",
            summary_advice="Risiko iritasi pernapasan umum; gunakan masker respirator N95/KN95 di luar.",
            health_advice="Seluruh masyarakat mulai berisiko mengalami iritasi pernapasan. Gunakan masker respirator (N95/KN95) saat di luar ruangan.",
            policy_action="Siapkan imbauan pengurangan emisi transportasi dan pembatasan olahraga luar ruang.",
        ),
    ),
    (
        225.4,
        EpaBadgeInfo(
            level_code="Level 5",
            category="5. Sangat Tidak Sehat",
            short_label="Sangat Tidak Sehat",
            range_text="125.5 – 225.4 µg/m³",
            color="#5b21b6",
            accent_color="#7c3aed",
            bg_color="#f5f3ff",
            border_color="#8b5cf6",
            tint_rgba="rgba(139, 92, 246, 0.11)",
            border_rgba="rgba(124, 58, 237, 0.36)",
            summary_advice="Hindari aktivitas luar ruang, tutup ventilasi, dan aktifkan penyaring HEPA.",
            health_advice="Peringatan kesehatan serius. Hindari aktivitas luar ruangan, tutup ventilasi, dan nyalakan pembersih udara (HEPA filter).",
            policy_action="Aktifkan Alarm Peringatan Dini Publik (>150 µg/m³) & pembatasan operasional sumber emisi.",
        ),
    ),
    (
        float("inf"),
        EpaBadgeInfo(
            level_code="Level 6",
            category="6. Berbahaya",
            short_label="Berbahaya (Hazardous)",
            range_text="> 225.4 µg/m³",
            color="#7f1d1d",
            accent_color="#991b1b",
            bg_color="#fef2f2",
            border_color="#991b1b",
            tint_rgba="rgba(153, 27, 27, 0.13)",
            border_rgba="rgba(153, 27, 27, 0.42)",
            summary_advice="Darurat kesehatan; tetap berada di dalam ruangan tertutup dengan filter aktif.",
            health_advice="Kondisi darurat kesehatan. Seluruh warga wajib tetap berada di dalam ruangan tertutup dengan penyaring udara aktif.",
            policy_action="Alarm darurat penuh: penghentian kegiatan luar ruang sekolah, pembatasan ketat kendaraan dan industri.",
        ),
    ),
]


def get_epa_badge_info(pm25_ugm3: float) -> EpaBadgeInfo:
    """Returns rich visual and health metadata for a PM2.5 value in ``µg/m³``."""
    val = max(0.0, float(pm25_ugm3))
    for upper_bound, info in EPA_TIERS:
        if val <= upper_bound:
            return info
    return EPA_TIERS[-1][1]


def _render_html(markup: str) -> None:
    """Renders raw HTML safely through Streamlit without CommonMark indented-code pitfalls."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_custom_css() -> None:
    """Injects the Atmospheric Liquid Glass CSS design system and accessibility rules."""
    _render_html(
        """
        <style>
        :root {
            /* Progressive oklab gradient interpolation token */
            --in-oklab: ;

            /* Tier 1: Core palette */
            --lg-accent: #0f766e;
            --lg-accent-deep: #115e59;
            --lg-accent-cyan: #0e7490;
            --lg-sky: #0284c7;
            --lg-indigo: #4338ca;
            --lg-emerald: #059669;
            --lg-danger: #b91c1c;

            /* Tier 2: Semantic ink & canvas */
            --lg-ink: #0b1324;
            --lg-ink-secondary: #2c3a4f;
            --lg-ink-muted: #475569;
            --lg-canvas: #eef4fa;

            /* Tier 3: Liquid Glass surface tokens */
            --lg-glass-bg: rgba(255, 255, 255, 0.62);
            --lg-glass-bg-strong: rgba(255, 255, 255, 0.78);
            --lg-glass-bg-subtle: rgba(255, 255, 255, 0.46);
            --lg-glass-fallback: rgba(255, 255, 255, 0.94);
            --lg-glass-border: rgba(255, 255, 255, 0.84);
            --lg-glass-outline: rgba(15, 23, 42, 0.09);
            --lg-glass-specular:
                inset 0 1px 0 0 rgba(255, 255, 255, 0.94),
                inset 0 -1px 0 0 rgba(148, 163, 184, 0.16);
            --lg-shadow-sm:
                0 2px 8px rgba(15, 23, 42, 0.04),
                0 1px 2px rgba(15, 23, 42, 0.03);
            --lg-shadow-md:
                0 10px 30px rgba(15, 23, 42, 0.065),
                0 2px 8px rgba(15, 23, 42, 0.04);
            --lg-shadow-lg:
                0 20px 48px rgba(15, 23, 42, 0.09),
                0 6px 18px rgba(15, 23, 42, 0.045);
            --lg-blur: blur(22px) saturate(185%);
            --lg-blur-soft: blur(14px) saturate(160%);

            /* Radii & typography */
            --lg-radius-panel: 1.5rem;
            --lg-radius-card: 1.25rem;
            --lg-radius-control: 0.875rem;
            --lg-radius-pill: 999px;
            --lg-font-sans: "SF Pro Display", "Segoe UI Variable", "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
            --lg-font-mono: "JetBrains Mono", "Cascadia Code", ui-monospace, SFMono-Regular, monospace;

            /* Browser UI theming */
            --lg-focus-ring: #0f766e;
            --lg-scrollbar-thumb: #64748b;
            --lg-scrollbar-track: #e1ecf6;

            color-scheme: light;
            accent-color: var(--lg-accent);
            scrollbar-color: var(--lg-scrollbar-thumb) var(--lg-scrollbar-track);
        }

        @supports (background: linear-gradient(in oklab, white, black)) {
            :root {
                --in-oklab: in oklab;
            }
        }

        /* Fallback scrollbar for browsers lacking scrollbar-color */
        @supports not (scrollbar-color: auto) {
            html,
            body,
            section[data-testid="stSidebar"] > div {
                scrollbar-width: auto;
            }
            ::-webkit-scrollbar {
                width: 12px;
                height: 12px;
            }
            ::-webkit-scrollbar-thumb {
                background: var(--lg-scrollbar-thumb);
                border-radius: 999px;
                border: 2px solid var(--lg-scrollbar-track);
            }
            ::-webkit-scrollbar-track {
                background: var(--lg-scrollbar-track);
            }
        }

        ::selection {
            background: rgba(15, 118, 110, 0.20);
            color: var(--lg-ink);
        }

        /* Atmospheric Liquid Glass Canvas */
        html,
        body,
        [data-testid="stAppViewContainer"] {
            font-family: var(--lg-font-sans);
            color: var(--lg-ink);
            line-height: 1.55;
        }

        [data-testid="stAppViewContainer"] {
            background-color: var(--lg-canvas);
            background-image:
                radial-gradient(ellipse 68% 52% at 10% 4%, rgba(14, 165, 233, 0.16), transparent 62%),
                radial-gradient(ellipse 58% 48% at 88% 8%, rgba(20, 184, 166, 0.15), transparent 60%),
                radial-gradient(ellipse 50% 46% at 78% 88%, rgba(99, 102, 241, 0.10), transparent 64%),
                radial-gradient(ellipse 62% 52% at 18% 92%, rgba(56, 189, 248, 0.11), transparent 64%),
                linear-gradient(160deg var(--in-oklab), #f3f8fd 0%, #eaf2fa 52%, #eef6f7 100%);
            background-attachment: fixed;
        }

        /* Translucent Floating Top Header */
        header[data-testid="stHeader"] {
            background: rgba(242, 248, 253, 0.54) !important;
            backdrop-filter: var(--lg-blur-soft);
            -webkit-backdrop-filter: var(--lg-blur-soft);
            border-block-end: 1px solid rgba(255, 255, 255, 0.72);
        }

        .block-container {
            padding-block-start: 1.5rem;
            padding-block-end: 3rem;
            max-width: 1380px;
        }

        /* Typography Hierarchy */
        .stMarkdown h1,
        .stMarkdown h2,
        .stMarkdown h3,
        .lg-hero h1,
        .lg-page-header h1,
        .lg-section-head h2,
        .lg-card h3,
        .lg-step-card h3 {
            color: var(--lg-ink);
            letter-spacing: -0.02em;
            text-wrap: balance;
        }

        .lg-lead,
        .lg-card p,
        .lg-step-card p,
        .lg-section-sub,
        .lg-callout-body {
            text-wrap: pretty;
            overflow-wrap: break-word;
        }

        /* Accessible Keyboard Focus Indicators */
        :where(
            a,
            button,
            input,
            select,
            textarea,
            summary,
            [role="tab"],
            [role="checkbox"],
            [role="slider"],
            [tabindex]
        ):focus-visible {
            outline: 2px solid var(--lg-focus-ring) !important;
            outline-offset: 3px !important;
        }

        /* Liquid Glass Sidebar */
        section[data-testid="stSidebar"] {
            background: rgba(255, 255, 255, 0.58) !important;
            backdrop-filter: blur(28px) saturate(190%);
            -webkit-backdrop-filter: blur(28px) saturate(190%);
            border-inline-end: 1px solid var(--lg-glass-border) !important;
            box-shadow:
                inset -1px 0 0 rgba(15, 23, 42, 0.05),
                12px 0 36px rgba(15, 23, 42, 0.04);
        }

        section[data-testid="stSidebar"] > div {
            background: transparent !important;
        }

        /* Sidebar Navigation Pills */
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
            border-radius: var(--lg-radius-control);
            padding-block: 0.55rem;
            padding-inline: 0.8rem;
            margin-block: 0.18rem;
            min-block-size: 2.6rem;
            border: 1px solid transparent;
            color: var(--lg-ink-secondary);
            transition: background-color 160ms ease-out, border-color 160ms ease-out, box-shadow 160ms ease-out;
        }

        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {
            background: rgba(255, 255, 255, 0.72);
            border-color: rgba(255, 255, 255, 0.92);
            box-shadow: var(--lg-shadow-sm);
            color: var(--lg-ink);
        }

        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
            background: linear-gradient(135deg var(--in-oklab), rgba(15, 118, 110, 0.14), rgba(14, 165, 233, 0.11));
            border-color: rgba(15, 118, 110, 0.28);
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.85),
                0 4px 12px rgba(15, 118, 110, 0.09);
            color: var(--lg-accent-deep);
            font-weight: 650;
        }

        .lg-sidebar-brand {
            padding: 0.95rem 1rem 0.9rem;
            margin-block-end: 0.85rem;
            border-radius: var(--lg-radius-card);
            background: linear-gradient(145deg var(--in-oklab), rgba(255, 255, 255, 0.82), rgba(240, 253, 250, 0.62));
            border: 1px solid var(--lg-glass-border);
            box-shadow: var(--lg-glass-specular), var(--lg-shadow-sm);
            corner-shape: squircle;
        }

        .lg-sidebar-eyebrow {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: var(--lg-accent);
            margin-block-end: 0.2rem;
        }

        .lg-sidebar-title {
            font-size: 1.08rem;
            font-weight: 750;
            color: var(--lg-ink);
            line-height: 1.25;
            margin: 0;
        }

        .lg-sidebar-sub {
            font-size: 0.78rem;
            color: var(--lg-ink-muted);
            margin-block-start: 0.25rem;
            line-height: 1.4;
        }

        .lg-ram-panel {
            background: var(--lg-glass-bg);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 0.8rem 0.82rem;
            box-shadow: var(--lg-glass-specular), var(--lg-shadow-sm);
            margin-block-start: 0.5rem;
            margin-block-end: 0.75rem;
            corner-shape: squircle;
        }

        .lg-ram-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            margin-block-end: 0.3rem;
        }

        .lg-ram-title {
            font-size: 0.82rem;
            font-weight: 700;
            color: var(--lg-ink);
            letter-spacing: -0.01em;
        }

        .lg-ram-count {
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--lg-accent-deep);
            background: rgba(15, 118, 110, 0.11);
            border: 1px solid rgba(15, 118, 110, 0.22);
            border-radius: var(--lg-radius-pill);
            padding: 0.12rem 0.56rem;
            white-space: nowrap;
            flex-shrink: 0;
            font-variant-numeric: tabular-nums;
        }

        .lg-ram-desc {
            font-size: 0.75rem;
            color: var(--lg-ink-muted);
            line-height: 1.42;
            margin-block-end: 0.65rem;
        }

        .lg-ram-list {
            list-style: none;
            padding: 0;
            margin: 0;
        }

        .lg-ram-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.3rem;
            padding-block: 0.4rem;
            font-size: 0.7rem;
        }

        .lg-ram-row:not(:last-child) {
            border-block-end: 1px solid rgba(15, 23, 42, 0.07);
        }

        .lg-ram-name {
            color: var(--lg-ink-secondary);
            font-weight: 560;
            line-height: 1.3;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            min-inline-size: 0;
        }

        .lg-ram-status {
            display: inline-flex;
            align-items: center;
            gap: 0.28rem;
            font-size: 0.66rem;
            font-weight: 660;
            white-space: nowrap;
            flex-shrink: 0;
            padding: 0.08rem 0.38rem;
            border-radius: var(--lg-radius-pill);
            font-variant-numeric: tabular-nums;
        }

        .lg-ram-status.is-active {
            color: #065f46;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(5, 150, 105, 0.28);
        }

        .lg-ram-status.is-standby {
            color: var(--lg-ink-muted);
            background: rgba(148, 163, 184, 0.13);
            border: 1px solid rgba(148, 163, 184, 0.24);
        }

        .lg-status-dot {
            inline-size: 0.45rem;
            block-size: 0.45rem;
            border-radius: 50%;
            flex-shrink: 0;
        }

        .lg-status-dot.is-active {
            background: #059669;
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22);
        }

        .lg-status-dot.is-standby {
            background: transparent;
            border: 1.5px solid #64748b;
        }

        .lg-sidebar-meta {
            margin-block-start: 0.85rem;
            padding: 0.7rem 0.85rem;
            border-radius: var(--lg-radius-control);
            background: var(--lg-glass-bg-subtle);
            border: 1px solid rgba(255, 255, 255, 0.72);
            font-size: 0.74rem;
            color: var(--lg-ink-muted);
            line-height: 1.5;
        }

        .lg-sidebar-meta strong {
            color: var(--lg-ink-secondary);
        }

        /* Liquid Glass Metric Cards */
        div[data-testid="stMetric"] {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 0.95rem 1.05rem;
            min-block-size: 6.85rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-md);
            corner-shape: squircle;
            transition: background-color 180ms ease-out, box-shadow 180ms ease-out;
        }

        @media (prefers-reduced-motion: no-preference) {
            div[data-testid="stMetric"] {
                transition:
                    transform 200ms ease-out,
                    background-color 180ms ease-out,
                    box-shadow 180ms ease-out;
            }
            div[data-testid="stMetric"]:hover {
                transform: translateY(-2px);
                background: var(--lg-glass-bg-strong);
                box-shadow:
                    var(--lg-glass-specular),
                    0 0 0 1px rgba(15, 118, 110, 0.16),
                    var(--lg-shadow-lg);
            }
        }

        div[data-testid="stMetricLabel"] p {
            font-size: 0.78rem !important;
            font-weight: 650 !important;
            color: var(--lg-ink-muted) !important;
            letter-spacing: 0.01em;
            white-space: normal !important;
            line-height: 1.3 !important;
        }

        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] > div,
        div[data-testid="stMetricValue"] * {
            font-size: clamp(0.96rem, 0.84rem + 0.32vw, 1.24rem) !important;
            font-weight: 760 !important;
            color: var(--lg-ink) !important;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: break-word !important;
            line-height: 1.24 !important;
        }

        div[data-testid="stMetricDelta"],
        div[data-testid="stMetricDelta"] > div,
        div[data-testid="stMetricDelta"] * {
            font-size: 0.74rem !important;
            font-weight: 600 !important;
            font-variant-numeric: tabular-nums;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            line-height: 1.3 !important;
        }

        /* Hero Panel (Home) */
        .lg-hero {
            position: relative;
            isolation: isolate;
            overflow: hidden;
            background: linear-gradient(
                135deg var(--in-oklab),
                rgba(255, 255, 255, 0.78) 0%,
                rgba(240, 250, 252, 0.66) 52%,
                rgba(232, 245, 253, 0.62) 100%
            );
            backdrop-filter: blur(28px) saturate(195%);
            -webkit-backdrop-filter: blur(28px) saturate(195%);
            border: 1px solid rgba(255, 255, 255, 0.90);
            border-radius: var(--lg-radius-panel);
            padding: clamp(1.4rem, 1.1rem + 1.4vw, 2.35rem);
            margin-block-end: 1.5rem;
            box-shadow:
                inset 0 1.5px 0 0 rgba(255, 255, 255, 0.96),
                inset 0 -1px 0 0 rgba(15, 118, 110, 0.12),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-lg);
            corner-shape: squircle;
        }

        .lg-hero::before {
            content: "";
            position: absolute;
            inset-block-start: -35%;
            inset-inline-end: -8%;
            inline-size: 24rem;
            block-size: 24rem;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(14, 165, 233, 0.22) 0%, rgba(15, 118, 110, 0.12) 45%, transparent 72%);
            pointer-events: none;
            z-index: -1;
        }

        .lg-hero::after {
            content: "";
            position: absolute;
            inset-block-end: -45%;
            inset-inline-start: 28%;
            inline-size: 20rem;
            block-size: 20rem;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(99, 102, 241, 0.12) 0%, transparent 70%);
            pointer-events: none;
            z-index: -1;
        }

        .lg-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.28rem 0.78rem;
            border-radius: var(--lg-radius-pill);
            background: rgba(15, 118, 110, 0.10);
            border: 1px solid rgba(15, 118, 110, 0.22);
            color: var(--lg-accent-deep);
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            margin-block-end: 0.85rem;
        }

        .lg-eyebrow-dot {
            inline-size: 0.42rem;
            block-size: 0.42rem;
            border-radius: 50%;
            background: var(--lg-accent);
        }

        .lg-hero h1 {
            font-size: clamp(1.55rem, 1.15rem + 1.45vw, 2.3rem) !important;
            font-weight: 780 !important;
            line-height: 1.18 !important;
            margin: 0 0 0.75rem 0 !important;
            max-width: 28ch;
        }

        .lg-lead {
            font-size: clamp(0.94rem, 0.9rem + 0.18vw, 1.03rem);
            color: var(--lg-ink-secondary);
            line-height: 1.62;
            max-width: 72ch;
            margin: 0;
        }

        .lg-tag-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-block-start: 1.15rem;
        }

        .lg-glass-chip {
            display: inline-flex;
            align-items: center;
            padding: 0.3rem 0.75rem;
            border-radius: var(--lg-radius-pill);
            background: rgba(255, 255, 255, 0.74);
            border: 1px solid rgba(255, 255, 255, 0.92);
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 0 0 1px rgba(15, 23, 42, 0.06);
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--lg-ink-secondary);
            font-variant-numeric: tabular-nums;
        }

        /* Subpage Header Strip */
        .lg-page-header {
            background: linear-gradient(
                135deg var(--in-oklab),
                rgba(255, 255, 255, 0.74) 0%,
                rgba(241, 248, 253, 0.62) 100%
            );
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-panel);
            padding: clamp(1.15rem, 1rem + 0.8vw, 1.65rem) clamp(1.25rem, 1rem + 1vw, 1.9rem);
            margin-block-end: 1.35rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-md);
            corner-shape: squircle;
        }

        .lg-page-header h1 {
            font-size: clamp(1.38rem, 1.1rem + 1vw, 1.92rem) !important;
            font-weight: 760 !important;
            line-height: 1.22 !important;
            margin: 0 0 0.45rem 0 !important;
        }

        .lg-page-header p {
            color: var(--lg-ink-secondary);
            font-size: 0.94rem;
            line-height: 1.55;
            max-width: 76ch;
            margin: 0;
        }

        /* Section Header */
        .lg-section-head {
            margin-block-start: 1.65rem;
            margin-block-end: 0.9rem;
        }

        .lg-section-eyebrow {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: var(--lg-accent);
            margin-block-end: 0.2rem;
        }

        .lg-section-head h2 {
            font-size: clamp(1.12rem, 1.02rem + 0.45vw, 1.36rem) !important;
            font-weight: 730 !important;
            margin: 0 !important;
            line-height: 1.3 !important;
        }

        .lg-section-sub {
            font-size: 0.88rem;
            color: var(--lg-ink-muted);
            margin-block-start: 0.25rem;
            margin-block-end: 0;
            max-width: 74ch;
        }

        /* Container-Query Responsive Grids */
        .lg-grid-shell {
            container-type: inline-size;
            inline-size: 100%;
        }

        .lg-step-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.95rem;
        }

        .lg-grid-3 {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.95rem;
        }

        .lg-epa-grid {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 0.8rem;
        }

        @container (max-width: 1080px) {
            .lg-epa-grid {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
        }

        @container (max-width: 920px) {
            .lg-step-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @container (max-width: 740px) {
            .lg-grid-3 {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @container (max-width: 560px) {
            .lg-step-grid,
            .lg-grid-3,
            .lg-epa-grid {
                grid-template-columns: minmax(0, 1fr);
            }
        }

        /* Liquid Glass Cards */
        .lg-card,
        .lg-step-card {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 1.2rem 1.3rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-md);
            corner-shape: squircle;
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
        }

        .lg-step-index {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            inline-size: 2rem;
            block-size: 2rem;
            border-radius: 0.7rem;
            background: linear-gradient(135deg var(--in-oklab), rgba(15, 118, 110, 0.14), rgba(14, 165, 233, 0.14));
            border: 1px solid rgba(15, 118, 110, 0.24);
            color: var(--lg-accent-deep);
            font-size: 0.78rem;
            font-weight: 760;
            font-variant-numeric: tabular-nums;
            margin-block-end: 0.15rem;
        }

        .lg-step-card h3,
        .lg-card h3 {
            font-size: 0.98rem !important;
            font-weight: 720 !important;
            margin: 0 !important;
            line-height: 1.35 !important;
        }

        .lg-step-card p,
        .lg-card p {
            font-size: 0.87rem;
            color: var(--lg-ink-secondary);
            line-height: 1.56;
            margin: 0;
        }

        .lg-card code,
        .lg-step-card code {
            font-family: var(--lg-font-mono);
            font-size: 0.82em;
            background: rgba(15, 23, 42, 0.06);
            padding: 0.08rem 0.34rem;
            border-radius: 0.35rem;
            color: var(--lg-ink);
        }

        /* Chronological Split Visual Bar */
        .lg-split-bar-card {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 1rem 1.25rem;
            margin-block-end: 1rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-sm);
        }

        .lg-split-track {
            display: flex;
            inline-size: 100%;
            min-block-size: 0.85rem;
            border-radius: var(--lg-radius-pill);
            overflow: hidden;
            gap: 3px;
            background: rgba(15, 23, 42, 0.06);
            padding: 3px;
            margin-block: 0.65rem;
        }

        .lg-split-seg {
            border-radius: var(--lg-radius-pill);
            min-block-size: 0.55rem;
        }

        .lg-split-legend {
            display: flex;
            flex-wrap: wrap;
            gap: 1.1rem;
            font-size: 0.82rem;
            color: var(--lg-ink-secondary);
        }

        .lg-split-legend-item {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-variant-numeric: tabular-nums;
        }

        .lg-swatch {
            inline-size: 0.65rem;
            block-size: 0.65rem;
            border-radius: 50%;
            flex-shrink: 0;
        }

        /* US EPA 6-Tier Glass Reference Tiles */
        .lg-epa-tile {
            position: relative;
            background: linear-gradient(160deg var(--in-oklab), var(--epa-tint), rgba(255, 255, 255, 0.72));
            backdrop-filter: var(--lg-blur-soft);
            -webkit-backdrop-filter: var(--lg-blur-soft);
            border: 1px solid var(--epa-border);
            border-radius: var(--lg-radius-card);
            padding: 0.95rem 1rem;
            min-block-size: 8.75rem;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.88),
                var(--lg-shadow-sm);
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
            corner-shape: squircle;
        }

        .lg-epa-tile-head {
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }

        .lg-epa-dot {
            inline-size: 0.6rem;
            block-size: 0.6rem;
            border-radius: 50%;
            background: var(--epa-accent);
            box-shadow: 0 0 0 3px var(--epa-tint);
            flex-shrink: 0;
        }

        .lg-epa-level {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            color: var(--epa-ink);
        }

        .lg-epa-title {
            font-size: 0.9rem;
            font-weight: 750;
            color: var(--epa-ink);
            line-height: 1.25;
        }

        .lg-epa-range {
            font-size: 0.78rem;
            font-weight: 680;
            color: var(--lg-ink);
            font-variant-numeric: tabular-nums;
            padding-block-end: 0.25rem;
            border-block-end: 1px solid rgba(15, 23, 42, 0.08);
        }

        .lg-epa-advice {
            font-size: 0.77rem;
            color: var(--lg-ink-secondary);
            line-height: 1.45;
            margin: 0;
        }

        /* Liquid Glass EPA Prediction Result Card */
        .lg-epa-result {
            position: relative;
            background: linear-gradient(145deg var(--in-oklab), var(--epa-tint), rgba(255, 255, 255, 0.78));
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--epa-border);
            border-inline-start: 4px solid var(--epa-accent);
            border-radius: var(--lg-radius-card);
            padding: 1.2rem 1.35rem;
            margin-block-end: 0.95rem;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.92),
                var(--lg-shadow-md);
            corner-shape: squircle;
        }

        .lg-epa-result-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.6rem;
        }

        .lg-epa-model-name {
            font-weight: 730;
            font-size: 0.96rem;
            color: var(--lg-ink);
            letter-spacing: -0.01em;
        }

        .lg-epa-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.28rem 0.75rem;
            border-radius: var(--lg-radius-pill);
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid var(--epa-border);
            color: var(--epa-ink);
            font-weight: 720;
            font-size: 0.78rem;
            font-variant-numeric: tabular-nums;
        }

        .lg-epa-value-row {
            display: flex;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin-block-start: 0.55rem;
        }

        .lg-epa-value {
            font-size: clamp(1.85rem, 1.55rem + 0.9vw, 2.35rem);
            font-weight: 800;
            color: var(--epa-ink);
            font-variant-numeric: tabular-nums;
            line-height: 1.1;
            letter-spacing: -0.03em;
        }

        .lg-epa-unit {
            font-size: 0.98rem;
            font-weight: 620;
            color: var(--lg-ink-secondary);
            margin-inline-start: 0.15rem;
        }

        .lg-delta-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.2rem 0.62rem;
            border-radius: var(--lg-radius-pill);
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid rgba(15, 23, 42, 0.10);
            font-size: 0.78rem;
            font-weight: 620;
            color: var(--lg-ink-secondary);
            font-variant-numeric: tabular-nums;
        }

        .lg-epa-divider {
            border: none;
            border-block-start: 1px solid var(--epa-border);
            opacity: 0.55;
            margin-block: 0.85rem;
        }

        .lg-epa-advisory-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.75rem;
        }

        .lg-epa-advisory-box {
            background: rgba(255, 255, 255, 0.64);
            border: 1px solid rgba(255, 255, 255, 0.84);
            border-radius: var(--lg-radius-control);
            padding: 0.68rem 0.85rem;
        }

        .lg-epa-advisory-label {
            font-size: 0.72rem;
            font-weight: 720;
            letter-spacing: 0.04em;
            color: var(--epa-ink);
            margin-block-end: 0.25rem;
        }

        .lg-epa-advisory-text {
            font-size: 0.84rem;
            color: var(--lg-ink-secondary);
            line-height: 1.48;
            margin: 0;
        }

        /* Model Specification Card (Page 3) */
        .lg-spec-card {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 1.2rem 1.35rem;
            margin-block-start: 0.75rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-md);
            corner-shape: squircle;
        }

        .lg-spec-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-block-end: 0.9rem;
        }

        .lg-spec-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 0.8rem;
        }

        .lg-spec-pane {
            background: rgba(255, 255, 255, 0.62);
            border: 1px solid rgba(255, 255, 255, 0.85);
            border-radius: var(--lg-radius-control);
            padding: 0.85rem 1rem;
        }

        .lg-spec-pane.is-pro {
            border-inline-start: 3px solid #059669;
            background: linear-gradient(145deg var(--in-oklab), rgba(16, 185, 129, 0.07), rgba(255, 255, 255, 0.72));
        }

        .lg-spec-pane.is-con {
            border-inline-start: 3px solid #b45309;
            background: linear-gradient(145deg var(--in-oklab), rgba(245, 158, 11, 0.08), rgba(255, 255, 255, 0.72));
        }

        .lg-spec-label {
            font-size: 0.74rem;
            font-weight: 740;
            letter-spacing: 0.04em;
            color: var(--lg-ink-muted);
            margin-block-end: 0.35rem;
        }

        .lg-spec-pane.is-pro .lg-spec-label {
            color: #065f46;
        }

        .lg-spec-pane.is-con .lg-spec-label {
            color: #92400e;
        }

        .lg-spec-body {
            font-size: 0.87rem;
            color: var(--lg-ink-secondary);
            line-height: 1.54;
            margin: 0;
        }

        /* Telemetry & Context Bar */
        .lg-telemetry-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.75rem 1.4rem;
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur-soft);
            -webkit-backdrop-filter: var(--lg-blur-soft);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 0.8rem 1.15rem;
            margin-block: 0.65rem 1rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-sm);
        }

        .lg-telemetry-item {
            display: flex;
            flex-direction: column;
            gap: 0.1rem;
        }

        .lg-telemetry-label {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            color: var(--lg-ink-muted);
        }

        .lg-telemetry-value {
            font-size: 0.86rem;
            font-weight: 660;
            color: var(--lg-ink);
            font-variant-numeric: tabular-nums;
        }

        /* Subtle Callout Card */
        .lg-callout {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur-soft);
            -webkit-backdrop-filter: var(--lg-blur-soft);
            border: 1px solid var(--lg-glass-border);
            border-inline-start: 3.5px solid var(--lg-accent);
            border-radius: var(--lg-radius-card);
            padding: 0.95rem 1.15rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-sm);
            height: 100%;
        }

        .lg-callout-label {
            font-size: 0.73rem;
            font-weight: 730;
            letter-spacing: 0.05em;
            color: var(--lg-accent-deep);
            margin-block-end: 0.28rem;
        }

        .lg-callout-body {
            font-size: 0.87rem;
            color: var(--lg-ink-secondary);
            line-height: 1.54;
            margin: 0;
        }

        /* Empty State */
        .lg-empty-state {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-panel);
            padding: 2.25rem 1.5rem;
            text-align: center;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-md);
            margin-block-start: 0.75rem;
        }

        .lg-empty-icon {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            inline-size: 3rem;
            block-size: 3rem;
            border-radius: 1rem;
            background: linear-gradient(135deg var(--in-oklab), rgba(15, 118, 110, 0.14), rgba(14, 165, 233, 0.14));
            border: 1px solid rgba(15, 118, 110, 0.24);
            color: var(--lg-accent-deep);
            margin-block-end: 0.85rem;
        }

        .lg-empty-state h3 {
            font-size: 1.08rem !important;
            font-weight: 730 !important;
            margin: 0 0 0.45rem 0 !important;
        }

        .lg-empty-state p {
            font-size: 0.9rem;
            color: var(--lg-ink-secondary);
            max-width: 56ch;
            margin: 0 auto;
            line-height: 1.55;
        }

        /* Navigation Guide Card */
        .lg-nav-card {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 1.15rem 1.25rem 0.95rem;
            min-block-size: 9.25rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-md);
            margin-block-end: 0.55rem;
            corner-shape: squircle;
        }

        .lg-nav-card-kicker {
            font-size: 0.72rem;
            font-weight: 730;
            letter-spacing: 0.06em;
            color: var(--lg-accent);
            margin-block-end: 0.28rem;
        }

        .lg-nav-card h3 {
            font-size: 1rem !important;
            font-weight: 730 !important;
            margin: 0 0 0.45rem 0 !important;
        }

        .lg-nav-card p {
            font-size: 0.86rem;
            color: var(--lg-ink-secondary);
            line-height: 1.52;
            margin: 0;
        }

        /* Streamlit Native Tabs as Floating Liquid Glass Segmented Pills */
        div[data-testid="stTabs"] [role="tablist"] {
            gap: 0.35rem;
            background: rgba(255, 255, 255, 0.50);
            backdrop-filter: var(--lg-blur-soft);
            -webkit-backdrop-filter: var(--lg-blur-soft);
            padding: 0.32rem;
            border-radius: var(--lg-radius-pill);
            border: 1px solid var(--lg-glass-border);
            box-shadow: var(--lg-glass-specular), 0 0 0 1px var(--lg-glass-outline);
            inline-size: fit-content;
            max-inline-size: 100%;
            overflow-x: auto;
        }

        div[data-testid="stTabs"] [role="tab"] {
            border-radius: var(--lg-radius-pill) !important;
            padding: 0.48rem 1rem !important;
            min-block-size: 2.35rem;
            color: var(--lg-ink-secondary) !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            border: 1px solid transparent !important;
            transition: background-color 150ms ease-out, color 150ms ease-out, box-shadow 150ms ease-out;
        }

        div[data-testid="stTabs"] [role="tab"]:hover {
            background: rgba(255, 255, 255, 0.65);
            color: var(--lg-ink) !important;
        }

        div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
            background: rgba(255, 255, 255, 0.92) !important;
            color: var(--lg-accent-deep) !important;
            border-color: rgba(15, 118, 110, 0.22) !important;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 1),
                0 3px 10px rgba(15, 23, 42, 0.08);
        }

        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Streamlit Native Form as Glass Workbench */
        div[data-testid="stForm"] {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border) !important;
            border-radius: var(--lg-radius-panel) !important;
            padding: 1.4rem 1.5rem !important;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-md);
            corner-shape: squircle;
        }

        .lg-form-group-title {
            font-size: 0.78rem;
            font-weight: 730;
            letter-spacing: 0.05em;
            color: var(--lg-accent-deep);
            padding-block-end: 0.4rem;
            margin-block: 0.85rem 0.55rem;
            border-block-end: 1px solid rgba(15, 23, 42, 0.09);
        }

        /* Streamlit Plotly Chart Glass Viewport */
        div[data-testid="stPlotlyChart"] {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 0.55rem 0.65rem 0.3rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-md);
            overflow: hidden;
        }

        /* Streamlit DataFrame Glass Frame */
        div[data-testid="stDataFrame"] {
            background: var(--lg-glass-bg-strong);
            backdrop-filter: var(--lg-blur-soft);
            -webkit-backdrop-filter: var(--lg-blur-soft);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 0.3rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-sm);
            overflow: hidden;
        }

        /* Streamlit Expander Glass Disclosure */
        div[data-testid="stExpander"] {
            background: var(--lg-glass-bg) !important;
            backdrop-filter: var(--lg-blur-soft);
            -webkit-backdrop-filter: var(--lg-blur-soft);
            border: 1px solid var(--lg-glass-border) !important;
            border-radius: var(--lg-radius-card) !important;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-sm);
            overflow: hidden;
        }

        /* Streamlit Alerts as Frosted Tinted Glass */
        div[data-testid="stAlert"] {
            background: var(--lg-glass-bg-strong) !important;
            backdrop-filter: var(--lg-blur-soft);
            -webkit-backdrop-filter: var(--lg-blur-soft);
            border-radius: var(--lg-radius-card) !important;
            border: 1px solid var(--lg-glass-border) !important;
            box-shadow: var(--lg-glass-specular), var(--lg-shadow-sm);
        }

        /* Liquid Glass Buttons & Page Links */
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {
            background: linear-gradient(135deg var(--in-oklab), var(--lg-accent) 0%, var(--lg-accent-cyan) 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(255, 255, 255, 0.34) !important;
            border-radius: var(--lg-radius-pill) !important;
            min-block-size: 2.8rem;
            font-weight: 680 !important;
            letter-spacing: 0.01em;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.38),
                0 8px 22px rgba(15, 118, 110, 0.24) !important;
            transition: box-shadow 160ms ease-out, filter 160ms ease-out;
        }

        button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover:not(:disabled) {
            background: linear-gradient(135deg var(--in-oklab), var(--lg-accent-deep) 0%, var(--lg-accent) 100%) !important;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.44),
                0 12px 26px rgba(15, 118, 110, 0.30) !important;
        }

        button[data-testid="stBaseButton-secondary"],
        button[data-testid="stBaseButton-secondaryFormSubmit"],
        [data-testid="stPageLink-NavLink"] {
            background: rgba(255, 255, 255, 0.72) !important;
            backdrop-filter: var(--lg-blur-soft);
            -webkit-backdrop-filter: var(--lg-blur-soft);
            color: var(--lg-ink) !important;
            border: 1px solid var(--lg-glass-border) !important;
            border-radius: var(--lg-radius-pill) !important;
            min-block-size: 2.55rem;
            font-weight: 620 !important;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px rgba(15, 23, 42, 0.08),
                var(--lg-shadow-sm) !important;
            transition: background-color 150ms ease-out, box-shadow 150ms ease-out;
        }

        button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
        button[data-testid="stBaseButton-secondaryFormSubmit"]:hover:not(:disabled),
        [data-testid="stPageLink-NavLink"]:hover {
            background: rgba(255, 255, 255, 0.92) !important;
            color: var(--lg-accent-deep) !important;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px rgba(15, 118, 110, 0.24),
                var(--lg-shadow-md) !important;
        }

        @media (prefers-reduced-motion: no-preference) {
            button[data-testid="stBaseButton-primary"],
            button[data-testid="stBaseButton-primaryFormSubmit"],
            button[data-testid="stBaseButton-secondary"],
            button[data-testid="stBaseButton-secondaryFormSubmit"],
            [data-testid="stPageLink-NavLink"] {
                transition:
                    scale 140ms ease-out,
                    box-shadow 160ms ease-out,
                    background-color 160ms ease-out;
            }
            button[data-testid="stBaseButton-primary"]:active:not(:disabled),
            button[data-testid="stBaseButton-primaryFormSubmit"]:active:not(:disabled),
            button[data-testid="stBaseButton-secondary"]:active:not(:disabled),
            button[data-testid="stBaseButton-secondaryFormSubmit"]:active:not(:disabled),
            [data-testid="stPageLink-NavLink"]:active {
                scale: 0.982;
            }
        }

        /* Frosted Input Wells */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {
            background: rgba(255, 255, 255, 0.78) !important;
            border-color: rgba(100, 116, 139, 0.34) !important;
            border-radius: var(--lg-radius-control) !important;
        }

        div[data-baseweb="select"] > div:hover,
        div[data-baseweb="input"] > div:hover {
            border-color: rgba(15, 118, 110, 0.56) !important;
        }

        /* Segmented Control & Pills (Liquid Glass) */
        div[data-testid="stButtonGroup"] {
            gap: 0.45rem;
        }

        button[data-testid="stBaseButton-segmented_control"],
        button[data-testid="stBaseButton-pills"] {
            background: rgba(255, 255, 255, 0.66) !important;
            backdrop-filter: var(--lg-blur-soft);
            -webkit-backdrop-filter: var(--lg-blur-soft);
            color: var(--lg-ink-secondary) !important;
            border: 1px solid rgba(15, 23, 42, 0.12) !important;
            border-radius: var(--lg-radius-pill) !important;
            font-weight: 620 !important;
            min-block-size: 2.55rem;
            padding-inline: 1rem !important;
            box-shadow: var(--lg-glass-specular), var(--lg-shadow-sm);
            transition: background-color 150ms ease-out, border-color 150ms ease-out, box-shadow 150ms ease-out;
        }

        button[data-testid="stBaseButton-segmented_control"]:hover,
        button[data-testid="stBaseButton-pills"]:hover {
            background: rgba(255, 255, 255, 0.90) !important;
            border-color: rgba(15, 118, 110, 0.34) !important;
            color: var(--lg-ink) !important;
        }

        button[data-testid="stBaseButton-segmented_controlActive"],
        button[data-testid="stBaseButton-pillsActive"] {
            background: linear-gradient(135deg var(--in-oklab), var(--lg-accent) 0%, var(--lg-accent-cyan) 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(255, 255, 255, 0.36) !important;
            border-radius: var(--lg-radius-pill) !important;
            font-weight: 680 !important;
            min-block-size: 2.55rem;
            padding-inline: 1.05rem !important;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.36),
                0 6px 18px rgba(15, 118, 110, 0.24) !important;
        }

        /* Guided Playground UX Components */
        .lg-grid-2 {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.95rem;
        }

        @container (max-width: 720px) {
            .lg-grid-2 {
                grid-template-columns: minmax(0, 1fr);
            }
        }

        .lg-mode-card {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 1.05rem 1.2rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-sm);
            corner-shape: squircle;
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
        }

        .lg-mode-card.is-selected {
            background: linear-gradient(
                145deg var(--in-oklab),
                rgba(15, 118, 110, 0.09) 0%,
                rgba(255, 255, 255, 0.84) 65%,
                rgba(14, 165, 233, 0.07) 100%
            );
            border-color: rgba(15, 118, 110, 0.38);
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.95),
                0 0 0 1px rgba(15, 118, 110, 0.16),
                var(--lg-shadow-md);
        }

        .lg-mode-card-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }

        .lg-mode-kicker {
            font-size: 0.72rem;
            font-weight: 740;
            letter-spacing: 0.06em;
            color: var(--lg-accent-deep);
        }

        .lg-mode-badge {
            font-size: 0.7rem;
            font-weight: 700;
            padding: 0.14rem 0.55rem;
            border-radius: var(--lg-radius-pill);
            background: rgba(15, 118, 110, 0.13);
            border: 1px solid rgba(15, 118, 110, 0.28);
            color: var(--lg-accent-deep);
        }

        .lg-mode-card h3 {
            font-size: 0.98rem !important;
            font-weight: 730 !important;
            margin: 0 !important;
            color: var(--lg-ink);
        }

        .lg-mode-card p {
            font-size: 0.85rem;
            color: var(--lg-ink-secondary);
            line-height: 1.52;
            margin: 0;
            text-wrap: pretty;
        }

        /* Scenario Briefing Card */
        .lg-brief-card {
            background: var(--lg-glass-bg);
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid var(--lg-glass-border);
            border-radius: var(--lg-radius-card);
            padding: 1.15rem 1.3rem;
            margin-block: 0.65rem 1rem;
            box-shadow:
                var(--lg-glass-specular),
                0 0 0 1px var(--lg-glass-outline),
                var(--lg-shadow-md);
            corner-shape: squircle;
        }

        .lg-brief-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-block-end: 0.75rem;
        }

        .lg-brief-timeline {
            font-size: 0.82rem;
            font-weight: 660;
            color: var(--lg-ink);
            font-variant-numeric: tabular-nums;
            background: rgba(255, 255, 255, 0.76);
            border: 1px solid rgba(15, 23, 42, 0.09);
            border-radius: var(--lg-radius-pill);
            padding: 0.24rem 0.72rem;
        }

        .lg-brief-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 0.75rem;
            margin-block-end: 0.9rem;
        }

        .lg-brief-box {
            background: rgba(255, 255, 255, 0.62);
            border: 1px solid rgba(255, 255, 255, 0.86);
            border-radius: var(--lg-radius-control);
            padding: 0.78rem 0.95rem;
        }

        .lg-brief-box.is-purpose {
            border-inline-start: 3px solid var(--lg-accent);
            background: linear-gradient(145deg var(--in-oklab), rgba(15, 118, 110, 0.07), rgba(255, 255, 255, 0.74));
        }

        .lg-brief-label {
            font-size: 0.72rem;
            font-weight: 740;
            letter-spacing: 0.05em;
            color: var(--lg-accent-deep);
            margin-block-end: 0.28rem;
        }

        .lg-brief-text {
            font-size: 0.86rem;
            color: var(--lg-ink-secondary);
            line-height: 1.5;
            margin: 0;
            text-wrap: pretty;
        }

        .lg-weather-heading {
            font-size: 0.74rem;
            font-weight: 730;
            letter-spacing: 0.05em;
            color: var(--lg-ink-muted);
            margin-block-end: 0.45rem;
        }

        .lg-weather-strip {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.55rem;
        }

        @container (max-width: 720px) {
            .lg-weather-strip {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
        }

        @container (max-width: 520px) {
            .lg-weather-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        .lg-weather-item {
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid rgba(255, 255, 255, 0.92);
            border-radius: var(--lg-radius-control);
            padding: 0.58rem 0.75rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        .lg-weather-key {
            font-size: 0.71rem;
            font-weight: 660;
            color: var(--lg-ink-muted);
            margin-block-end: 0.14rem;
        }

        .lg-weather-val {
            font-size: 0.88rem;
            font-weight: 730;
            color: var(--lg-ink);
            font-variant-numeric: tabular-nums;
            line-height: 1.3;
        }

        .lg-weather-sub {
            font-size: 0.73rem;
            color: var(--lg-ink-secondary);
            line-height: 1.35;
            margin-block-start: 0.12rem;
        }

        /* Persistent Field Helper Note */
        .lg-field-hint {
            font-size: 0.76rem;
            color: var(--lg-ink-muted);
            line-height: 1.4;
            margin-block-start: -0.35rem;
            margin-block-end: 0.65rem;
        }

        /* Executive Verdict Banner (Results) */
        .lg-verdict-card {
            background: linear-gradient(
                135deg var(--in-oklab),
                rgba(255, 255, 255, 0.82) 0%,
                rgba(240, 253, 250, 0.72) 55%,
                rgba(236, 247, 254, 0.70) 100%
            );
            backdrop-filter: var(--lg-blur);
            -webkit-backdrop-filter: var(--lg-blur);
            border: 1px solid rgba(15, 118, 110, 0.28);
            border-radius: var(--lg-radius-panel);
            padding: 1.25rem 1.4rem;
            margin-block: 0.5rem 1.1rem;
            box-shadow:
                inset 0 1.5px 0 rgba(255, 255, 255, 0.96),
                var(--lg-shadow-md);
            corner-shape: squircle;
        }

        .lg-verdict-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 0.75rem;
            margin-block: 0.7rem 0.85rem;
        }

        .lg-verdict-tile {
            background: rgba(255, 255, 255, 0.74);
            border: 1px solid rgba(255, 255, 255, 0.92);
            border-radius: var(--lg-radius-control);
            padding: 0.75rem 0.92rem;
            box-shadow: var(--lg-shadow-sm);
        }

        .lg-verdict-tile-label {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: var(--lg-ink-muted);
            margin-block-end: 0.2rem;
        }

        .lg-verdict-tile-val {
            font-size: clamp(1.08rem, 0.95rem + 0.45vw, 1.38rem);
            font-weight: 780;
            color: var(--lg-ink);
            font-variant-numeric: tabular-nums;
            line-height: 1.24;
        }

        .lg-verdict-tile-sub {
            font-size: 0.78rem;
            color: var(--lg-ink-secondary);
            margin-block-start: 0.2rem;
            line-height: 1.38;
        }

        .lg-verdict-summary {
            font-size: 0.9rem;
            color: var(--lg-ink);
            line-height: 1.56;
            margin: 0;
            text-wrap: pretty;
        }

        .lg-diff-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-block-start: 0.75rem;
        }

        .lg-diff-chip {
            display: inline-flex;
            align-items: center;
            padding: 0.24rem 0.68rem;
            border-radius: var(--lg-radius-pill);
            background: rgba(15, 118, 110, 0.11);
            border: 1px solid rgba(15, 118, 110, 0.26);
            color: var(--lg-accent-deep);
            font-size: 0.77rem;
            font-weight: 660;
            font-variant-numeric: tabular-nums;
        }

        .lg-empty-steps {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.65rem;
            margin-block-start: 1.2rem;
            text-align: start;
        }

        .lg-empty-step {
            background: rgba(255, 255, 255, 0.68);
            border: 1px solid rgba(255, 255, 255, 0.88);
            border-radius: var(--lg-radius-control);
            padding: 0.72rem 0.88rem;
        }

        .lg-empty-step-title {
            font-size: 0.8rem;
            font-weight: 720;
            color: var(--lg-ink);
            margin-block-end: 0.2rem;
        }

        .lg-empty-step-desc {
            font-size: 0.76rem;
            color: var(--lg-ink-secondary);
            line-height: 1.42;
            margin: 0;
        }

        /* Touch-friendly target boost */
        @media (pointer: coarse) {
            button[data-testid^="stBaseButton-"],
            [data-testid="stPageLink-NavLink"],
            div[data-testid="stTabs"] [role="tab"],
            section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
                min-block-size: 2.85rem;
            }
        }

        /* Fallback when backdrop-filter is unsupported */
        @supports not ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))) {
            :root {
                --lg-glass-bg: var(--lg-glass-fallback);
                --lg-glass-bg-strong: #ffffff;
                --lg-glass-bg-subtle: rgba(255, 255, 255, 0.92);
            }
            section[data-testid="stSidebar"] {
                background: #f8fbfe !important;
            }
        }

        /* Respect reduced transparency preference */
        @media (prefers-reduced-transparency: reduce) {
            :root {
                --lg-glass-bg: #ffffff;
                --lg-glass-bg-strong: #ffffff;
                --lg-glass-bg-subtle: #f8fafc;
                --lg-blur: none;
                --lg-blur-soft: none;
            }
            section[data-testid="stSidebar"],
            header[data-testid="stHeader"] {
                background: #f8fafc !important;
                backdrop-filter: none !important;
                -webkit-backdrop-filter: none !important;
            }
        }

        /* Reinforce contrast when user requests higher contrast */
        @media (prefers-contrast: more) {
            :root {
                --lg-glass-bg: #ffffff;
                --lg-glass-bg-strong: #ffffff;
                --lg-glass-border: #334155;
                --lg-glass-outline: #334155;
                --lg-ink-secondary: #0f172a;
                --lg-ink-muted: #1e293b;
                --lg-scrollbar-thumb: #334155;
            }
        }

        /* Windows High Contrast / Forced Colors Mode support */
        @media (forced-colors: active) {
            .lg-hero,
            .lg-page-header,
            .lg-card,
            .lg-step-card,
            .lg-epa-tile,
            .lg-epa-result,
            .lg-spec-card,
            .lg-telemetry-bar,
            .lg-callout,
            .lg-empty-state,
            .lg-nav-card,
            .lg-mode-card,
            .lg-brief-card,
            .lg-verdict-card,
            .lg-ram-panel,
            .lg-sidebar-brand,
            div[data-testid="stMetric"],
            div[data-testid="stForm"],
            div[data-testid="stPlotlyChart"],
            div[data-testid="stDataFrame"] {
                border: 1px solid CanvasText !important;
                box-shadow: none !important;
                background: Canvas !important;
                color: CanvasText !important;
            }
            :where(a, button, input, select, [role="tab"]):focus-visible {
                outline: 2px solid Highlight !important;
            }
        }
        </style>
        """
    )


def render_html_block(markup: str) -> None:
    """Public helper to render multi-line custom HTML without CommonMark code-block leakage."""
    _render_html(markup)


def render_hero_banner(
    eyebrow: str,
    title: str,
    subtitle_html: str,
    tags: list[str] | None = None,
) -> None:
    """Renders the primary Liquid Glass hero banner for the Home page."""
    chips_html = ""
    if tags:
        chips = "".join(f'<span class="lg-glass-chip">{escape(tag)}</span>' for tag in tags)
        chips_html = f'<div class="lg-tag-row">{chips}</div>'

    _render_html(
        f"""
        <header class="lg-hero">
            <div class="lg-eyebrow"><span class="lg-eyebrow-dot" aria-hidden="true"></span>{escape(eyebrow)}</div>
            <h1>{escape(title)}</h1>
            <p class="lg-lead">{subtitle_html}</p>
            {chips_html}
        </header>
        """
    )


def render_page_header(
    eyebrow: str,
    title: str,
    subtitle_html: str,
    meta_chips: list[str] | None = None,
) -> None:
    """Renders a cohesive Liquid Glass header strip for interior pages."""
    chips_html = ""
    if meta_chips:
        chips = "".join(f'<span class="lg-glass-chip">{escape(chip)}</span>' for chip in meta_chips)
        chips_html = f'<div class="lg-tag-row">{chips}</div>'

    _render_html(
        f"""
        <header class="lg-page-header">
            <div class="lg-eyebrow"><span class="lg-eyebrow-dot" aria-hidden="true"></span>{escape(eyebrow)}</div>
            <h1>{escape(title)}</h1>
            <p>{subtitle_html}</p>
            {chips_html}
        </header>
        """
    )


def render_section_header(title: str, subtitle: str | None = None, eyebrow: str | None = None) -> None:
    """Renders a clean editorial section heading with optional eyebrow and subtitle."""
    eyebrow_html = f'<div class="lg-section-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    sub_html = f'<p class="lg-section-sub">{escape(subtitle)}</p>' if subtitle else ""
    _render_html(
        f"""
        <div class="lg-section-head">
            {eyebrow_html}
            <h2>{escape(title)}</h2>
            {sub_html}
        </div>
        """
    )


def render_step_cards(steps: list[tuple[str, str, str]], columns: int = 4) -> None:
    """Renders a container-responsive grid of Liquid Glass numbered step cards."""
    grid_class = "lg-step-grid" if columns == 4 else "lg-grid-3"
    cards_html = "".join(
        f"""
        <article class="lg-step-card">
            <div class="lg-step-index" aria-hidden="true">{escape(code)}</div>
            <h3>{escape(title)}</h3>
            <p>{body_html}</p>
        </article>
        """
        for code, title, body_html in steps
    )
    _render_html(f'<div class="lg-grid-shell"><div class="{grid_class}">{cards_html}</div></div>')


def render_epa_reference_grid() -> None:
    """Renders all 6 US EPA PM2.5 status categories in a responsive Liquid Glass grid."""
    tiles = []
    for _, badge in EPA_TIERS:
        tiles.append(
            f"""
            <article class="lg-epa-tile" style="
                --epa-tint: {badge.tint_rgba};
                --epa-border: {badge.border_rgba};
                --epa-accent: {badge.accent_color};
                --epa-ink: {badge.color};
            ">
                <div class="lg-epa-tile-head">
                    <span class="lg-epa-dot" aria-hidden="true"></span>
                    <span class="lg-epa-level">{escape(badge.level_code)}</span>
                </div>
                <div class="lg-epa-title">{escape(badge.short_label)}</div>
                <div class="lg-epa-range">{escape(badge.range_text)}</div>
                <p class="lg-epa-advice">{escape(badge.summary_advice)}</p>
            </article>
            """
        )
    _render_html(f'<div class="lg-grid-shell"><div class="lg-epa-grid">{"".join(tiles)}</div></div>')


def render_air_quality_guide_image() -> None:
    """Renders the IQAir US EPA vs China (Beijing) PM2.5 threshold comparison guide image."""
    if not IQAIR_GUIDE_IMAGE_PATH.exists():
        render_epa_reference_grid()
        return

    _, mid_col, _ = st.columns([0.08, 0.84, 0.08])
    with mid_col:
        st.image(
            str(IQAIR_GUIDE_IMAGE_PATH),
            caption=(
                "Perbandingan Ambang Batas PM2.5 (µg/m³): US AQI (US EPA 2024), China AQI (Beijing), "
                "dan Pedoman WHO 2024 (0–5.0 µg/m³) · Sumber: IQAir"
            ),
            width="stretch",
        )
    render_callout_card(
        label="Sumber: IQAir · Perbandingan Standar US EPA vs Tiongkok (Beijing)",
        body_html=(
            "Label status kesehatan otomatis pada sistem ini mengikuti standar <strong>US EPA PM2.5 (2024)</strong> "
            "yang lebih ketat (sesuai stasiun pemantau Kedubes AS Beijing), sedangkan kolom <strong>China PM2.5 / "
            "China AQI</strong> menunjukkan ambang batas resmi Tiongkok sebagai konteks lokal Beijing."
        ),
    )


def render_telemetry_bar(items: list[tuple[str, str]]) -> None:
    """Renders a horizontal Liquid Glass metadata strip with key-value telemetry pairs."""
    blocks = "".join(
        f"""
        <div class="lg-telemetry-item">
            <span class="lg-telemetry-label">{escape(label)}</span>
            <span class="lg-telemetry-value">{escape(value)}</span>
        </div>
        """
        for label, value in items
    )
    _render_html(f'<div class="lg-telemetry-bar">{blocks}</div>')


def render_callout_card(label: str, body_html: str) -> None:
    """Renders a calm Liquid Glass callout panel with an accent edge."""
    _render_html(
        f"""
        <aside class="lg-callout">
            <div class="lg-callout-label">{escape(label)}</div>
            <p class="lg-callout-body">{body_html}</p>
        </aside>
        """
    )


def render_epa_result_card(
    model_name: str,
    pm25_val: float,
    lag1_val: float | None = None,
    timesfm_pi: tuple[float, float] | None = None,
    actual_val: float | None = None,
) -> None:
    """Renders a Liquid Glass prediction readout card with US EPA badge and advisory blocks."""
    badge = get_epa_badge_info(pm25_val)

    chips: list[str] = []
    if actual_val is not None:
        err = abs(pm25_val - actual_val)
        chips.append(f'<span class="lg-delta-chip">Selisih dari fakta asli: {err:.2f} µg/m³</span>')
    if lag1_val is not None:
        diff = pm25_val - lag1_val
        trend_word = "Naik" if diff > 0.05 else ("Turun" if diff < -0.05 else "Stabil")
        chips.append(
            f'<span class="lg-delta-chip">{trend_word} {diff:+.2f} µg/m³ dari 1 jam lalu ({lag1_val:.1f})</span>'
        )
    if timesfm_pi is not None:
        chips.append(
            f'<span class="lg-delta-chip">Rentang keyakinan P10–P90: {timesfm_pi[0]:.1f} – {timesfm_pi[1]:.1f} µg/m³</span>'
        )
    chips_html = "".join(chips)

    _render_html(
        f"""
        <article class="lg-epa-result" style="
            --epa-tint: {badge.tint_rgba};
            --epa-border: {badge.border_rgba};
            --epa-accent: {badge.accent_color};
            --epa-ink: {badge.color};
        ">
            <div class="lg-epa-result-top">
                <span class="lg-epa-model-name">{escape(model_name)}</span>
                <span class="lg-epa-pill">
                    <span class="lg-epa-dot" aria-hidden="true"></span>
                    {escape(badge.short_label)} · {escape(badge.range_text)}
                </span>
            </div>
            <div class="lg-epa-value-row">
                <div class="lg-epa-value">
                    {pm25_val:.2f}<span class="lg-epa-unit">µg/m³</span>
                </div>
                {chips_html}
            </div>
            <hr class="lg-epa-divider">
            <div class="lg-epa-advisory-grid">
                <div class="lg-epa-advisory-box">
                    <div class="lg-epa-advisory-label">Saran Kesehatan</div>
                    <p class="lg-epa-advisory-text">{escape(badge.health_advice)}</p>
                </div>
                <div class="lg-epa-advisory-box">
                    <div class="lg-epa-advisory-label">Tindakan Peringatan Dini</div>
                    <p class="lg-epa-advisory-text">{escape(badge.policy_action)}</p>
                </div>
            </div>
        </article>
        """
    )
