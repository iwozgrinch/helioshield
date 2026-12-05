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

CUSTOM_CSS = "\n".join([
    "<style>",
    "@import url('https://fonts.googleapis.com/css2?family=STIX+Two+Text:wght@400;600;700&display=swap');",
    "html, body, .stApp, [data-testid='stAppViewContainer'], [data-testid='stHeader'],",
    "[data-testid='stSidebar'], [data-testid='stMarkdownContainer'], [data-testid='stCaptionContainer'],",
    "[data-testid='stHeading'], [data-testid='stMetricValue'], [data-testid='stMetricLabel'],",
    "[data-testid='stAlert'], h1, h2, h3, h4, p, span, div, label, button, input, select,",
    ".stTabs [data-baseweb='tab'], .stTabs [data-baseweb='tab'] * {",
    f"  font-family: {IEEE_SERIF_CSS} !important;",
    "}",
    ".block-container { padding-top: 2.2rem; padding-bottom: 2rem; }",
    "div[data-testid='stMetricValue'] { font-size: 1.75rem !important; }",
    ".hl {",
    "  position: relative;",
    "  display: inline-block;",
    "  padding: 0.04em 0.36em 0.08em 0.32em;",
    "  margin: 0 0.04em;",
    "  color: #161616 !important;",
    "  font-weight: 600;",
    "  z-index: 1;",
    "  white-space: nowrap;",
    "}",
    ".hl::before {",
    "  content: '';",
    "  position: absolute;",
    "  left: -2px;",
    "  right: -3px;",
    "  top: 12%;",
    "  bottom: 6%;",
    "  z-index: -1;",
    "  mix-blend-mode: multiply;",
    "}",
    ".hl-maroon::before {",
    "  background: linear-gradient(94deg, rgba(139, 30, 63, 0.24) 0%, rgba(162, 42, 76, 0.32) 68%, rgba(122, 24, 52, 0.20) 100%);",
    "  transform: rotate(-1.0deg) skewX(-6deg);",
    "  border-radius: 3px 6px 4px 5px / 6px 3px 5px 4px;",
    "}",
    ".hl-red::before {",
    "  background: linear-gradient(95deg, rgba(192, 57, 43, 0.24) 0%, rgba(214, 72, 56, 0.32) 70%, rgba(176, 46, 34, 0.20) 100%);",
    "  transform: rotate(0.8deg) skewX(-5deg);",
    "  border-radius: 5px 3px 6px 4px / 4px 6px 3px 5px;",
    "}",
    ".hl-rust::before {",
    "  background: linear-gradient(93deg, rgba(204, 85, 0, 0.25) 0%, rgba(224, 102, 24, 0.34) 68%, rgba(186, 74, 0, 0.20) 100%);",
    "  transform: rotate(-0.8deg) skewX(-6deg);",
    "  border-radius: 4px 6px 3px 5px / 5px 3px 6px 4px;",
    "}",
    ".hl-emerald::before {",
    "  background: linear-gradient(95deg, rgba(16, 124, 84, 0.24) 0%, rgba(28, 148, 102, 0.32) 72%, rgba(12, 108, 72, 0.20) 100%);",
    "  transform: rotate(0.7deg) skewX(-5deg);",
    "  border-radius: 6px 4px 5px 3px / 3px 5px 4px 6px;",
    "}",
    ".hl-forest::before {",
    "  background: linear-gradient(94deg, rgba(34, 94, 52, 0.26) 0%, rgba(46, 116, 66, 0.34) 70%, rgba(28, 80, 44, 0.21) 100%);",
    "  transform: rotate(-0.9deg) skewX
