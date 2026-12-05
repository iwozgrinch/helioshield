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

IEEE_SERIF_CSS = (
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

st.set_page_config(page_title="HelioShield | Bengaluru Urban Heat Intelligence", layout="wide")

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=STIX+Two+Text:wght@400;600;700&display=swap');
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
    [data-testid="stSidebar"], [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
    [data-testid="stHeading"], [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
    [data-testid="stAlert"], h1, h2, h3, h4, p, span, div, label, button, input, select,
    .stTabs [data-baseweb="tab"], .stTabs [data-baseweb="tab"] * {
        font-family: __IEEE_FONT__ !important;
    }
    .block-container { padding-top: 2.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetricValue"] { font-size: 1.75rem !important; }

    .hl {
        position: relative;
        display: inline-block;
        padding: 0.04em 0.34em 0.08em 0.30em;
        margin: 0 0.04em;
        color: #111111 !important;
        font-weight: 600;
        z-index: 1;
        white-space: nowrap;
    }
    .hl::before {
        content: "";
        position: absolute;
        left: -2px;
        right: -3px;
        top: 12%;
        bottom: 6%;
        z-index: -1;
        mix-blend-mode: multiply;
    }
    .hl-yellow::before {
        background: linear-gradient(94deg, rgba(255, 243, 38, 0.78) 0%, rgba(250, 255, 56, 0.90) 65%, rgba(245, 232, 20, 0.65) 100%);
        transform: rotate(-1.1deg) skewX(-6deg);
        border-radius: 3px 6px 4px 5px / 6px 3px 5px 4px;
    }
    .hl-pink::before {
        background: linear-gradient(96deg, rgba(255, 105, 180, 0.58) 0%, rgba(255, 125, 195, 0.74) 70%, rgba(
