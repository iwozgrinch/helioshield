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

FONT_STACK = '"STIX Two Text", "Times New Roman", "Liberation Serif", "DejaVu Serif", Georgia, serif'

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["STIX Two Text", "Times New Roman", "Liberation Serif", "DejaVu Serif", "Georgia", "serif"]

st.set_page_config(page_title="HelioShield | Bengaluru Heat Intelligence", layout="wide")

CSS_LINES = [
    "<style>",
    "@import url('https://fonts.googleapis.com/css2?family=STIX+Two+Text:wght@400;600;700&display=swap');",
    "html, body, .stApp, [data-testid='stAppViewContainer'], [data-testid='stHeader'], [data-testid='stSidebar'],",
    "[data-testid='stMarkdownContainer'], [data-testid='stCaptionContainer'], [data-testid='stHeading'],",
    "[data-testid='stMetricValue'], [data-testid='stMetricLabel'], [data-testid='stAlert'],",
    "h1, h2, h3, h4, p, span, div, label, button, input, select, .stTabs [data-baseweb='tab'], .stTabs [data-baseweb='tab'] * {",
    f"  font-family: {FONT_STACK} !important;",
    "}",
    ".block-container { padding-top: 2.2rem; padding-bottom: 2rem; }",
    "div[data-testid='stMetricValue'] { font-size: 1.75rem !important; }",
    ".hl { position: relative; display: inline-block; padding: 0.04em 0.34em 0.08em 0.30em; margin: 0 0.04em; color: #161616 !important; font-weight: 600; z-index: 1; white-space: nowrap; }",
    ".hl::before { content: ''; position: absolute; left: -2px; right: -3px; top: 12%; bottom: 6%; z-index: -1; mix-blend-mode: multiply; border-radius: 4px 6px 3px 5px; }",
    ".hl-maroon::before { background: rgba(148, 34, 68, 0.27); transform: rotate(-1.0deg) skewX(-5deg); }",
    ".hl-red::before { background: rgba(198, 56, 42, 0.27); transform: rotate(0.8deg) skewX(-5deg); }",
    ".hl-rust::before { background: rgba(208, 88, 12, 0.28); transform: rotate(-0.8deg) skewX(-5deg); }",
    ".hl-emerald::before { background: rgba(20, 134, 90, 0.27); transform: rotate(0.7deg) skewX(-5deg); }",
    ".hl-forest::before { background: rgba(36, 98, 54, 0.29); transform: rotate(-0.9deg) skewX(-5deg); }",
    ".hl-fresh::before { background: rgba(92, 174, 76, 0.29); transform: rotate(0.6deg) skewX(-5deg); }",
    "</style>",
]
st.markdown("\n".join(CSS_LINES), unsafe_allow_html=True)

PALETTE = {"maroon", "red", "rust", "emerald", "forest", "fresh"}


def hl(text: str, color: str = "rust") -> str:
    c = color if color in PALETTE else "rust"
    return f'<span class="hl hl-{c}">{text}</span>'


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent if APP_DIR.name == "scripts" else APP_DIR
BASES = [APP_DIR, REPO_ROOT]
SUBDIRS = ["", "data", "data/processed", "data/raw", "data/satellite", "outputs", "outputs/maps", "outputs/rasters", "outputs/reports", "scripts"]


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
            for p in b.rglob(f"*{ext}"):
                if not any(x.startswith(".") for x in p.parts) and p.is_file():
                    out.append(p)
    return sorted(set(out))


@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def make_grid(series: pd.Series, bins: int) -> np.ndarray:
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy()
    if vals.size == 0:
        return np.zeros((bins, bins))
    n = bins * bins
    sampled = vals[np.linspace(0, vals.size - 1, n).astype(int)] if vals.size >= n else np.resize(vals, n)
    return sampled.reshape((bins, bins))


st.markdown(
    f"<h1>HelioShield — {hl('Bengaluru Urban Heat Intelligence', 'maroon')} &amp; {hl('Cool-Roof Simulation', 'emerald')}</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    f"Area-wise {hl('OpenStreetMap', 'forest')} building footprint analytics across {hl('Peenya', 'rust')}, {hl('Whitefield', 'emerald')}, {hl('Electronic City', 'fresh')}, and {hl('HSR Layout', 'maroon')} with {hl('model estimates', 'red')} (no metered or GEE data).",
    unsafe_allow_html=True,
)
st.divider()

csv_path = find_asset("bengaluru_4areas_sim.csv")
if csv_path is None:
    st.error("Missing `bengaluru_4areas_sim.csv` in repository.")
    st.stop()

df = load_csv(str(csv_path)).copy()
df["area_m2"] = pd.to_numeric(df["area_m2"], errors="coerce")
df = df.dropna(subset=["location", "area_m2"])
df = df[df["area_m2"] > 0]

st.sidebar.markdown(f"<h2>{hl('HelioShield Controls', 'maroon')}</h2>", unsafe_allow_html=True)
areas = ["All Areas"] + sorted(df["location"].unique().tolist())
area_choice = st.sidebar.selectbox("Select Bengaluru Area", areas)

st.sidebar.divider()
st.sidebar.markdown(f"<h3>{hl('Cool-Roof Parameters', 'rust')}</h3>", unsafe_allow_html=True)
albedo_new = st.sidebar.slider("Proposed Cool-Roof Albedo", 0.30, 0.90, 0.70, 0.05)
albedo_old = st.sidebar.slider("Baseline Roof Albedo", 0.05, 0.50, 0.20, 0.05)
irradiance = st.sidebar.slider("Solar Irradiance (W/m²)", 300.0, 900.0, 550.0, 25.0)
cooling_share = st.sidebar.slider("Cooling Load Share", 0.10, 0.80, 0.35, 0.05)
cop = st.sidebar.slider("Cooling System COP", 1.5, 5.0, 3.0, 0.1)
tariff = st.sidebar.slider("Electricity Tariff (INR/kWh)", 4.0, 14.0, 8.0, 0.5)
hours_yr = st.sidebar.slider("Cooling Hours / Year", 500.0, 3000.0, 1500.0, 100.0)

st.sidebar.divider()
st.sidebar.markdown(f"<h3>{hl('Spatial Grid', 'forest')}</h3>", unsafe_allow_html=True)
grid_bins = st.sidebar.slider("Spatial Grid Bins", 10, 30, 18, 2)

filtered = df.copy() if area_choice == "All Areas" else df[df["location"] == area_choice].copy()
if filtered.empty:
    st.warning("No buildings found for this selection.")
    st.stop()

d_alb = max(0.0, albedo_new - albedo_old)
kw_roof = (irradiance * d_alb * filtered["area_m2"]) / 1000.0
filtered["sim_kwh_saved"] = kw_roof * cooling_share / cop * hours_yr
filtered["sim_bill_savings_inr"] = filtered["sim_kwh_saved"] * tariff
filtered["co2_avoided_kg"] = filtered["sim_kwh_saved"] * 0.716

max_a = filtered["area_m2"].max()
filtered["built_up_idx"] = filtered["area_m2"] / max_a if max_a > 0 else 0.0
filtered["heat_relief_kw"] = kw_roof
if "priority_score_est" not in filtered.columns:
    filtered["priority_score_est"] = filtered["built_up_idx"]

t1, t2, t3, t4 = st.tabs(["Overview", "OSM Footprints", "NDVI / NDBI / LST Spatial Views", "Priority & Export"])

with t1:
    st.markdown(f"<h2>Simulation Summary — {hl(area_choice, 'rust')}</h2>", unsafe_allow_html=True)
    st.markdown(
        f"Projected {hl('annual electricity saved', 'emerald')}, {hl('bill savings', 'fresh')}, and {hl('roof area', 'maroon')} under {hl('prototype assumptions', 'red')}.",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Buildings Analysed", f"{len(filtered):,}")
    c2.metric("Total Roof Area", f"{filtered['area_m2'].sum():,.0f} m²")
    c3.metric("Annual Savings", f"{filtered['sim_kwh_saved'].sum() / 1000.0:,.2f} MWh")
    c4.metric("Bill Savings", f"₹{filtered['sim_bill_savings_inr'].sum():,.0f}")

    st.divider()
    reg = df.groupby("location", as_index=False).agg(buildings=("building_id", "count"), total_area_m2=("area_m2", "sum"))
    reg["est_mwh"] = (irradiance * d_alb * reg["total_area_m2"]) / 1000.0 * cooling_share / cop * hours_yr / 1000.0

    lcol, rcol = st.columns(2)
    with lcol:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(reg["location"], reg["est_mwh"], color="#1b5e3a")
        ax.set_title("Estimated Annual Savings by Area (MWh)", fontsize=11)
        ax.set_ylabel("MWh / year")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with rcol:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(reg["location"], reg["buildings"], color="#8b263e")
        ax.set_title("OSM Building Footprints by Area", fontsize=11)
        ax.set_ylabel("Buildings")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    for img_name, cap in [("bengaluru_comparison.png", "Bengaluru Regional Comparison"), ("peenya_overview.png", "Peenya Spatial Overview")]:
        p = find_asset(img_name)
        if p is not None:
            st.image(str(p), caption=cap, use_container_width=True)

with t2:
    st.markdown(f"<h2>{hl('OpenStreetMap', 'forest')} Footprint Profile — {hl(area_choice, 'maroon')}</h2>", unsafe_allow_html=True)
    st.markdown(f"Roof footprint areas in {hl('square meters', 'fresh')} projected to {hl('UTM Zone 43N (EPSG:32643)', 'rust')}.", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Footprints", f"{len(filtered):,}")
    m2.metric("Mean Area", f"{filtered['area_m2'].mean():,.1f} m²")
    m3.metric("Median Area", f"{filtered['area_m2'].median():,.1f} m²")
    m4.metric("Max Area", f"{filtered['area_m2'].max():,.0f} m²")

    bins = [0, 150, 500, 2000, np.inf]
    labels = ["<150 m²", "150–500 m²", "500–2,000 m²", ">2,000 m²"]
    cat = filtered.copy()
    cat["size_class"] = pd.cut(cat["area_m2"], bins=bins, labels=labels)
    summary = cat.groupby("size_class", observed=False, as_index=False).agg(
        buildings=("building_id", "count"),
        total_area_m2=("area_m2", "sum"),
        est_mwh=("sim_kwh_saved", lambda s: s.sum() / 1000.0),
    )

    acol, bcol = st.columns(2)
    with acol:
        fig, ax = plt.subplots(figsize=(6, 4))
        clipped = cat["area_m2"].clip(upper=cat["area_m2"].quantile(0.95))
        ax.hist(clipped, bins=30, color="#246b45", edgecolor="white")
        ax.set_title("Footprint Area Distribution (Up to 95th Pct)", fontsize=11)
        ax.set_xlabel("Area (m²)")
        ax.set_ylabel("Buildings")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with bcol:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(summary["size_class"], summary["total_area_m2"] / 1e5, color="#b84a14")
        ax.set_title("Roof Area by Size Class (×100,000 m²)", fontsize=11)
        ax.set_xlabel("Area (×100,000 m²)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.dataframe(summary.round(2), use_container_width=True, hide_index=True)

    vecs = find_ext((".geojson", ".gpkg"))
    if vecs and HAS_GPD:
        chosen_vec = st.selectbox("Local Vector Footprints", vecs, format_func=lambda p: p.name)
        gdf = gpd.read_file(chosen_vec)
        if not gdf.empty:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            gdf.head(2500).plot(ax=ax, color="#2e7d52", edgecolor="#163d28", linewidth=0.2, alpha=0.85)
            ax.set_title(f"Footprints — {chosen_vec.name}", fontsize=11)
            ax.set_axis_off()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

with t3:
    st.markdown(f"<h2>{hl('NDVI', 'emerald')} / {hl('NDBI', 'rust')} / {hl('LST', 'red')} Spatial Views</h2>", unsafe_allow_html=True)
    st.markdown(f"Renders exported {hl('GeoTIFF', 'forest')} rasters when available; otherwise displays {hl('footprint spatial profiles', 'maroon')} from OSM records.", unsafe_allow_html=True)

    s1, s2, s3 = st.tabs(["NDVI", "NDBI", "LST"])
    all_tifs = find_ext((".tif", ".tiff"))

    def show_layer(key: str, title: str, kws: list, cmap: str, col: str, cbar: str):
        matches = [p for p in all_tifs if any(k in p.stem.lower() for k in kws)]
        if matches and HAS_RAS:
            sel = st.selectbox(f"{key} GeoTIFF", matches, format_func=lambda p: p.name, key=f"sel_{key}")
            with rasterio.open(sel) as src:
                raw = src.read(1, out_shape=(min(src.height, 900), min(src.width, 900)), masked=True, resampling=Resampling.nearest)
                arr = np.ma.masked_invalid(raw)
                vals = arr.compressed()
                vmin, vmax = np.percentile(vals, [2, 98]) if vals.size else (0.0, 1.0)
                fig, ax = plt.subplots(figsize=(8, 4))
                im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_title(f"{title} — {sel.name}", fontsize=11)
                fig.colorbar(im, ax=ax, shrink=0.85, label=cbar)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                return

        grid = make_grid(filtered[col], grid_bins)
        fig, ax = plt.subplots(figsize=(8, 4))
        im = ax.imshow(grid, cmap=cmap, aspect="auto")
        ax.set_title(f"{title} (Footprint Profile — {area_choice})", fontsize=11)
        ax.set_xlabel("Bin X")
        ax.set_ylabel("Bin Y")
        fig.colorbar(im, ax=ax, shrink=0.85, label=cbar)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with s1:
        show_layer("NDVI", "NDVI Vegetation Context", ["ndvi"], "RdYlGn", "built_up_idx", "Footprint Ratio")
    with s2:
        show_layer("NDBI", "NDBI Built-Up Context", ["ndbi"], "YlOrBr", "built_up_idx", "Built-Up Index")
    with s3:
        show_layer("LST", "LST / Roof Heat Relief Proxy", ["lst", "land_surface_temperature"], "inferno", "heat_relief_kw", "Est. Heat Relief (kW)")

with t4:
    st.markdown(f"<h2>{hl('Priority Buildings', 'maroon')} &amp; {hl('CSV Export', 'emerald')}</h2>", unsafe_allow_html=True)
    top_n = st.slider("Top Buildings", 5, 50, 15, 5)
    want_cols = ["building_id", "location", "area_m2", "priority_score_est", "heat_relief_kw", "sim_kwh_saved", "sim_bill_savings_inr", "co2_avoided_kg"]
    cols = [c for c in want_cols if c in filtered.columns]
    top_df = filtered.sort_values("sim_kwh_saved", ascending=False)[cols].head(top_n).round(2)
    st.dataframe(top_df, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Simulation CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="helioshield_simulation_results.csv",
        mime="text/csv",
    )

st.divider()
st.markdown(f"HelioShield | {hl('Bengaluru Cool-Roof & Urban Heat Prototype', 'forest')}", unsafe_allow_html=True)
