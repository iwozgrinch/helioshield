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
