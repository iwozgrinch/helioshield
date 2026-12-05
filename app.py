from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import geopandas as gpd
    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False

try:
    import rasterio
    from rasterio.enums import Resampling
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


# ==============================================================================
# 1. PAGE CONFIG & IEEE TYPOGRAPHY
# ==============================================================================

IEEE_SERIF_CSS_STACK = (
    '"STIX Two Text", "Times New Roman", "Liberation Serif", '
    '"Nimbus Roman", "DejaVu Serif", Georgia, serif'
)

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = [
    "STIX Two Text",
    "Times New Roman",
    "Liberation Serif",
    "Nimbus Roman",
    "DejaVu Serif",
    "Georgia",
    "serif",
]

st.set_page_config(
    page_title="HelioShield | Bengaluru Urban Heat Intelligence",
    layout="wide",
)

st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=STIX+Two+Text:wght@400;600;700&display=swap');

        html, body, .stApp, [data-testid="stAppViewContainer"],
        [data-testid="stHeader"], [data-testid="stSidebar"],
        [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
        [data-testid="stHeading"], [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"], [data-testid="stAlert"],
        h1, h2, h3, h4, h5, h6, p, span, div, label, li, button, input, select, textarea,
        .stTabs [data-baseweb="tab"], .stTabs [data-baseweb="tab"] * {{
            font-family: {IEEE_SERIF_CSS_STACK} !important;
        }}

        h1, [data-testid="stHeading"] h1 {{
            font-size: 2.35rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.01em;
        }}

        h2, [data-testid="stHeading"] h2 {{
            font-size: 1.65rem !important;
            font-weight: 700 !important;
        }}

        h3, [data-testid="stHeading"] h3 {{
            font-size: 1.3rem !important;
            font-weight: 600 !important;
        }}

        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{
            font-size: 0.96rem !important;
        }}

        .block-container {{
            padding-top: 2.2rem;
            padding-bottom: 2rem;
        }}

        div[data-testid="stMetricValue"] {{
            font-size: 1.75rem !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent if APP_DIR.name == "scripts" else APP_DIR

SEARCH_BASES = [APP_DIR, REPO_ROOT]
ASSET_SUBDIRS = [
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

st.title("HelioShield")
st.markdown("### AI-Driven Urban Heat Intelligence & Cool-Roof Simulation — Bengaluru")
st.caption(
    "OpenStreetMap building footprint analytics and cool-roof simulation prototype for "
    "Peenya, Whitefield, Electronic City, and HSR Layout. All energy, financial, and "
    "spatial proxy views are derived from footprint records and user-selected assumptions."
)
st.divider()


# ==============================================================================
# 2. FILE DISCOVERY & CACHED LOADERS
# ==============================================================================

def find_asset(filename: str) -> Path | None:
    for base in SEARCH_BASES:
        for sub in ASSET_SUBDIRS:
            candidate = (base / sub / filename) if sub else (base / filename)
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


def discover_files(extensions: tuple[str, ...]) -> list[Path]:
    matches = []
    for base in SEARCH_BASES:
        if not base.exists():
            continue
        for ext in extensions:
            for p in base.rglob(f"*{ext}"):
                if any(part.startswith(".") for part in p.parts):
                    continue
                if p.is_file():
                    matches.append(p)
    return sorted(set(matches))


@st.cache_data(show_spinner=False)
def load_sim_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def build_footprint_grid(sub_df: pd.DataFrame, value_col: str, grid_size: int = 18) -> np.ndarray:
    """
    Create a deterministic 2D grid profile from ordered building records when
    raw satellite rasters are not yet exported into the repository.
    """
    vals = pd.to_numeric(sub_df[value_col], errors="coerce").dropna().to_numpy()
    if vals.size == 0:
        return np.zeros((grid_size, grid_size))

    target_len = grid_size * grid_size
    if vals.size >= target_len:
        idx = np.linspace(0, vals.size - 1, target_len).astype(int)
        sampled = vals[idx]
    else:
        sampled = np.resize(vals, target_len)

    return sampled.reshape((grid_size, grid_size))


def render_raster_or_proxy(
    raster_key: str,
    title: str,
    description: str,
    keywords: list[str],
    cmap: str,
    proxy_metric_col: str,
    proxy_cbar_label: str,
    grid_bins: int,
) -> None:
    st.subheader(title)
    st.caption(description)

    all_tifs = discover_files((".tif", ".tiff"))
    matched = [
