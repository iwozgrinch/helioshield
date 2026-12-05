
    
  
from pathlib import Path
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

FONT_STACK = '"STIX Two Text", "Times New Roman", "Liberation Serif", "DejaVu Serif", Georgia, serif'
st.set_page_config(page_title="HelioShield | Bengaluru Heat Intelligence", layout="wide")

CSS_LINES = [
    "<style>",
    "@import url('https://fonts.googleapis.com/css2?family=STIX+Two+Text:ital,wght@0,400;0,600;0,700;1,400;1,600;1,700&display=swap');",
    ":root { color-scheme: dark; --hs-bg:#080808; --hs-panel:#151515; --hs-panel-2:#202020; --hs-text:#f1eee4; --hs-muted:#b8c0b5; --hs-border:#354238; --hs-butter:#F3E2A0; --hs-butter-edge:#E7CF78; }",
    "html, body, .stApp, [data-testid='stAppViewContainer'] { background:#080808 !important; color:#f1eee4 !important; }",
    "[data-testid='stHeader'] { background:rgba(8,8,8,.96) !important; }",
    "[data-testid='stSidebar'] { background:#101010 !important; border-right:1px solid #354238; }",
    "[data-testid='stMain'], [data-testid='stMainBlockContainer'], .block-container { color:#f1eee4 !important; }",
    "[data-testid='stMarkdownContainer'], [data-testid='stCaptionContainer'], [data-testid='stHeading'],",
    "[data-testid='stMetricValue'], [data-testid='stMetricLabel'], [data-testid='stAlert'],",
    "h1, h2, h3, h4, p, span, div, label, button, input, select, textarea,",
    ".stTabs [data-baseweb='tab'], .stTabs [data-baseweb='tab'] * {",
    f"font-family:{FONT_STACK} !important; color:#f1eee4;",
    "}",
    ".block-container { padding-top:2.2rem; padding-bottom:2rem; }",
    "div[data-testid='stMetricValue'] { font-size:1.75rem !important; color:#F3E2A0 !important; }",
    "div[data-testid='stMetricLabel'] { color:#c8d0c5 !important; }",
    "[data-testid='stVerticalBlockBorderWrapper'], [data-testid='stExpander'], [data-testid='stDataFrame'],",
    "[data-testid='stTable'], [data-testid='stAlert'] { background:#151515 !important; border-color:#354238 !important; }",
    "[data-testid='stDataFrame'] * { color:#f1eee4 !important; }",
    ".stTabs [data-baseweb='tab-list'] { gap:.35rem; border-bottom:1px solid #354238; }",
    ".stTabs [data-baseweb='tab'] { color:#c8d0c5 !important; }",
    ".stTabs [aria-selected='true'] { color:#F3E2A0 !important; border-bottom-color:#F3E2A0 !important; }",
    "button[kind='primary'], [data-testid='stDownloadButton'] button { background:#F3E2A0 !important; color:#172018 !important; border:1px solid #E7CF78 !important; font-weight:700 !important; }",
    "button[kind='secondary'] { background:#202020 !important; color:#f1eee4 !important; border:1px solid #526052 !important; }",
    "input, textarea, [data-baseweb='select'] > div, [data-baseweb='input'] > div { background:#202020 !important; color:#f1eee4 !important; border-color:#526052 !important; }",
    "[data-testid='stSlider'] [role='slider'] { background:#F3E2A0 !important; border-color:#F3E2A0 !important; }",
    "[data-testid='stSlider'] [data-testid='stTickBar'] { background:#8d9b8d !important; }",
    "hr { border-color:#354238 !important; }",
    ".hl { position:relative; display:inline; padding:.02em .20em .06em; margin:0 .025em; color:#202014 !important; font-weight:700; font-style:italic; text-decoration:underline; text-decoration-color:rgba(75,61,20,.55); text-decoration-thickness:1px; text-underline-offset:2px; z-index:1; white-space:normal; border-radius:3px; background:linear-gradient( transparent 12%, rgba(243,226,160,.96) 12%, rgba(243,226,160,.96) 88%, transparent 88%); box-shadow:2px 0 0 rgba(243,226,160,.96), -2px 0 0 rgba(243,226,160,.96);",
    "}",
    ".hl::before { content:none !important; }",
    "</style>",
]
st.markdown("\\n".join(CSS_LINES), unsafe_allow_html=True)

PALETTE = {"maroon", "red", "rust", "emerald", "forest", "fresh"}

def hl(text, color="rust"):
    # Every marked keyword uses the same warm butter-yellow highlighter.
    return f'<span class="hl"><strong><em><u>{text}</u></em></strong></span>'

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent if APP_DIR.name == "scripts" else APP_DIR
BASES = [APP_DIR, REPO_ROOT]
SUBDIRS = ["", "data", "data/processed", "data/raw", "data/satellite", "outputs",
           "outputs/maps", "outputs/rasters", "outputs/reports", "scripts"]

def find_asset(name):
    for base in BASES:
        for sub in SUBDIRS:
            p = (base / sub / name) if sub else (base / name)
            if p.exists() and p.is_file():
                return p
    return None

def find_ext(exts):
    found = []
    for base in BASES:
        if base.exists():
            for ext in exts:
                found.extend(p for p in base.rglob(f"*{ext}")
                             if p.is_file() and not any(x.startswith(".") for x in p.parts))
    return sorted(set(found))

@st.cache_data(show_spinner=False)
def load_csv(path):
    return pd.read_csv(path)

def make_grid(series, bins):
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy()
    if vals.size == 0:
        return np.zeros((bins, bins))
    n = bins * bins
    vals = vals[np.linspace(0, vals.size - 1, n).astype(int)] if vals.size >= n else np.resize(vals, n)

