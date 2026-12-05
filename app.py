from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import geopandas as gpd
    HAS_GPD = True
except ImportError:
    HAS_GPD = False

try:
    import rasterio
    from rasterio.enums import Resampling
    HAS_RAS = True
except ImportError:
    HAS_RAS = False

FONT_STACK = (
    '"STIX Two Text", "Times New Roman", "Liberation Serif", '
    '"DejaVu Serif", Georgia, serif'
)

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = [
    "STIX Two Text",
    "Times New Roman",
    "Liberation Serif",
    "DejaVu Serif",
    "Georgia",
    "serif",
]

st.set_page_config(
    page_title="HelioShield | Bengaluru Heat Intelligence",
    layout="wide",
)

CSS_LINES = [
    "<style>",
    "@import url('https://fonts.googleapis.com/css2?"
    "family=STIX+Two+Text:wght@400;600;700&display=swap');",
    "html, body, .stApp, [data-testid='stAppViewContainer'],",
    "[data-testid='stHeader'], [data-testid='stSidebar'],",
    "[data-testid='stMarkdownContainer'],",
    "[data-testid='stCaptionContainer'],",
    "[data-testid='stHeading'], [data-testid='stMetricValue'],",
    "[data-testid='stMetricLabel'], [data-testid='stAlert'],",
    "h1, h2, h3, h4, p, span, div, label, button, input,",
    "select, .stTabs [data-baseweb='tab'],",
    ".stTabs [data-baseweb='tab'] * {",
    f"  font-family: {FONT_STACK} !important;",
    "}",
    ".block-container {",
    "  padding-top: 2.2rem;",
    "  padding-bottom: 2rem;",
    "}",
    "div[data-testid='stMetricValue'] {",
    "  font-size: 1.75rem !important;",
    "}",
    ".hl {",
    "  position: relative;",
    "  display: inline-block;",
    "  padding: 0.04em 0.34em 0.08em 0.30em;",
    "  margin: 0 0.04em;",
    "  color: #161616 !important;",
    "  font-weight: 600;",
    "  z-index: 1;",
    "  white-space: nowrap;",
    "}",
    ".hl::before {",
    "  content: '';",
    "  position: absolute;",
    "  left: -2px; right: -3px; top: 12%; bottom: 6%;",
    "  z-index: -1;",
    "  mix-blend-mode: multiply;",
    "  border-radius: 4px 6px 3px 5px;",
    "}",
    ".hl-maroon::before {",
    "  background: rgba(148, 34, 68, 0.27);",
    "  transform: rotate(-1.0deg) skewX(-5deg);",
    "}",
    ".hl-red::before {",
    "  background: rgba(198, 56, 42, 0.27);",
    "  transform: rotate(0.8deg) skewX(-5deg);",
    "}",
    ".hl-rust::before {",
    "  background: rgba(208, 88, 12, 0.28);",
    "  transform: rotate(-0.8deg) skewX(-5deg);",
    "}",
    ".hl-emerald::before {",
    "  background: rgba(20, 134, 90, 0.27);",
    "  transform: rotate(0.7deg) skewX(-5deg);",
    "}",
    ".hl-forest::before {",
    "  background: rgba(36, 98, 54, 0.29);",
    "  transform: rotate(-0.9deg) skewX(-5deg);",
    "}",
    ".hl-fresh::before {",
    "  background: rgba(92, 174, 76, 0.29);",
    "  transform: rotate(0.6deg) skewX(-5deg);",
    "}",
    "</style>",
]

st.markdown("\n".join(CSS_LINES), unsafe_allow_html=True)

PALETTE = {
    "maroon",
    "red",
    "rust",
    "emerald",
    "forest",
    "fresh",
}


def hl(text: str, color: str = "rust") -> str:
    c = color if color in PALETTE else "rust"
    return f'<span class="hl hl-{c}">{text}</span>'


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent if APP_DIR.name == "scripts" else APP_DIR
BASES = [APP_DIR, REPO_ROOT]
SUBDIRS = [
    "",
    "data",
    "data/processed",
    "data/raw",
    "data/satellite",
    "outputs",
    "outputs/maps",
    "outputs/rasters",
    "outputs/reports",
    "scripts",
]


def find_asset(name: str):
    for b in BASES:
        for s in SUBDIRS:
            p = (b / s / name) if s else (b / name)
            if p.exists() and p.is_file():
                return p
    return None


def find_ext(exts: tuple):
    out = []
    for b in BASES:
        if not b.exists():
            continue
        for ext in exts:
            for p in b.rglob("*" + ext):
                hidden = any(x.startswith(".") for x in p.parts)
                if not hidden and p.is_file():
                    out.append(p)
    return sorted(set(out))


@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def make_grid(series: pd.Series, bins: int) -> np.ndarray:
    s = pd.to_numeric(series, errors="coerce").dropna()
    vals = s.to_numpy()
    if vals.size == 0:
        return np.zeros((bins, bins))
    n = bins * bins
    if vals.size >= n:
        idx = np.linspace(0, vals.size - 1, n).astype(int)
        sampled = vals[idx]
    else:
        sampled = np.resize(vals, n)
    return sampled.reshape((bins, bins))


st.markdown(
    "<h1>HelioShield — "
    + hl("Bengaluru Urban Heat Intelligence", "maroon")
    + "
