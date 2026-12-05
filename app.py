
    
  
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

try:
    import rasterio
except ImportError:
    rasterio = None

# ============================================================
# 1. PAGE CONFIGURATION & CLEAN LAYOUT
# ============================================================

st.set_page_config(
    page_title="HelioShield | Bengaluru Urban Heat Intelligence",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent if APP_DIR.name == "scripts" else APP_DIR
SEARCH_BASES = [APP_DIR, REPO_ROOT]
ASSET_SUBDIRS = [
    "", "data", "data/processed", "data/raw",
    "outputs", "outputs/maps", "outputs/reports",
    "scripts",
]

st.title("HelioShield")
st.markdown(
    "**AI-Driven Urban Heat Intelligence & Cool-Roof Simulation — Bengaluru**"
)
st.caption(
    "Built on OpenStreetMap building footprints, satellite-derived indicators "
    "and physics-informed thermal modeling. Outputs are prototype estimates."
)
st.divider()


# ============================================================
# 2. DATA LOADING + OPTIONAL SATELLITE INDICATORS
# ============================================================

def find_file(filename: str):
    for base in SEARCH_BASES:
        for sub in ASSET_SUBDIRS:
            candidate = (base / sub / filename) if sub else (base / filename)
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def load_raster_preview(path_str: str):
    if rasterio is None:
        return None, None
    with rasterio.open(path_str) as src:
        arr = src.read(1, masked=True).astype("float32")
        bounds = tuple(src.bounds)
        crs = str(src.crs)
    arr = np.ma.masked_invalid(arr)
    return arr, {"bounds": bounds, "crs": crs}


def find_indicator_csv():
    candidates = [
        "bengaluru_building_indicators.csv",
        "building_indicators.csv",
        "bengaluru_4areas_indicators.csv",
        "all_building_indicators.csv",
    ]
    for name in candidates:
        p = find_file(name)
        if p is not None:
            return p

