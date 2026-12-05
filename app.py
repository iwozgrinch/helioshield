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
# 1. PAGE CONFIG, IEEE TYPOGRAPHY & CLEAN STYLING
# ==============================================================================

IEEE_SERIF_STACK = [
    "Times New Roman",
    "Liberation Serif",
    "Nimbus Roman",
    "STIX Two Text",
    "DejaVu Serif",
    "Georgia",
    "serif",
]

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = IEEE_SERIF_STACK

st.set_page_config(
    page_title="HelioShield | Bengaluru Urban Heat Intelligence",
    layout="wide",
)

st.markdown(
    """
    <style>
        html, body, [class*="css"], .stApp, .stMarkdown, .stText,
        [data-testid="stSidebar"], [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"], button, input, select, textarea,
        .stTabs [data-baseweb="tab"] {
            font-family: "Times New Roman", "Liberation Serif", "Nimbus Roman", "STIX Two Text", Georgia, serif !important;
        }
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.7rem;
        }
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

RASTER_CONFIG = {
    "NDVI": {
        "label": "NDVI (Vegetation Index)",
        "keywords": ["ndvi"],
        "cmap": "RdYlGn",
        "empty_msg": (
            "No NDVI GeoTIFF found in the repository. Run GEE/satellite processing "
            "offline in Colab and export an NDVI raster to data/satellite/ or outputs/rasters/."
        ),
    },
    "NDBI": {
        "label": "NDBI (Built-Up Index)",
        "keywords": ["ndbi"],
        "cmap": "YlOrBr",
        "empty_msg": (
            "No NDBI GeoTIFF found in the repository. Export an NDBI raster from "
            "offline satellite processing to display it here."
        ),
    },
    "LST": {
        "label": "LST (Land Surface Temperature)",
        "keywords": ["lst", "land_surface_temperature", "land-surface-temperature"],
        "cmap": "inferno",
        "empty_msg": (
            "No LST GeoTIFF found in the repository. Export a processed LST raster "
            "from offline satellite processing to display it here."
        ),
    },
}

st.title("HelioShield")
st.markdown("**AI-Driven Urban Heat Intelligence & Cool-Roof Simulation — Bengaluru**")
st.caption(
    "OpenStreetMap building footprints and cool-roof thermal simulation prototype. "
    "No Google Earth Engine login is required at runtime; electricity and financial "
    "figures are simulation estimates, not metered measurements."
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


def render_raster_layer(raster_key: str) -> None:
    cfg = RASTER_CONFIG[raster_key]
    st.subheader(cfg["label"])

    all_tifs = discover_files((".tif", ".tiff"))
    matched = [
        p for p in all_tifs
        if any(k in p.stem.lower() for k in cfg["keywords"])
    ]

    if not matched:
        st.info(cfg["empty_msg"])
        return

    if not HAS_RASTERIO:
        st.warning("Install `rasterio` in `requirements.txt` to render GeoTIFF rasters.")
        return

    selected = st.selectbox(
        f"Select {raster_key} Raster",
        matched,
        format_func=lambda p: p.name,
        key=f"raster_select_{raster_key}",
    )

    try:
        with rasterio.open(selected) as src:
            out_h = min(src.height, 1000)
            out_w = min(src.width, 1000)
            arr = np.ma.masked_invalid(
                src.read(
                    1,
                    out_shape=(out_h, out_w),
                    masked=True,
                    resampling=Resampling.nearest,
                )
            )
            valid = arr.compressed()
            if valid.size == 0:
                st.warning("Selected raster contains no valid pixel values.")
                return

            vmin, vmax = np.percentile(valid, [2, 98])
            if vmin == vmax:
                vmin, vmax = float(valid.min()), float(valid.max()) + 1e-6

            fig, ax = plt.subplots(figsize=(8, 4.5))
            im = ax.imshow(arr, cmap=cfg["cmap"], vmin=vmin, vmax=vmax)
            ax.set_title(f"{cfg['label']} — {selected.name}", fontsize=11)
            ax.set_xlabel("Columns")
            ax.set_ylabel("Rows")
            fig.colorbar(im, ax=ax, shrink=0.85, label="Pixel Value")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            m1, m2, m3 = st.columns(3)
            m1.metric("Width (px)", f"{src.width:,}")
            m2.metric("Height (px)", f"{src.height:,}")
            m3.metric("CRS", str(src.crs) if src.crs else "Unspecified")
    except Exception as exc:
        st.error(f"Could not render `{selected.name}`: {exc}")


# ==============================================================================
# 3. LOAD MAIN DATASET
# ==============================================================================

csv_path = find_asset("bengaluru_4areas_sim.csv")
if csv_path is None:
    st.error(
        "Could not find `bengaluru_4areas_sim.csv`. "
        "Place it in the repository root or `data/processed/bengaluru_4areas_sim.csv`."
    )
    st.stop()

df = load_sim_csv(str(csv_path)).copy()

required_cols = {"location", "area_m2", "building_id"}
missing_cols = sorted(required_cols - set(df.columns))
if missing_cols:
    st.error(f"Missing required columns in CSV: {missing_cols}")
    st.stop()

df["area_m2"] = pd.to_numeric(df["area_m2"], errors="coerce")
df = df.dropna(subset=["location", "area_m2"])
df = df[df["area_m2"] > 0]


# ==============================================================================
# 4. SIDEBAR SIMULATION CONTROLS
# ==============================================================================

st.sidebar.header("HelioShield Controls")
st.sidebar.subheader("Study Area")

available_areas = sorted(df["location"].unique().tolist())
area_choice = st.sidebar.selectbox(
    "Select Bengaluru Area",
    ["All Areas"] + available_areas,
)

st.sidebar.divider()
st.sidebar.subheader("Cool-Roof Simulation Parameters")

albedo_new = st.sidebar.slider("Proposed Cool-Roof Albedo", 0.30, 0.90, 0.70, 0.05)
albedo_old = st.sidebar.slider("Baseline Roof Albedo", 0.05, 0.50, 0.20, 0.05)
irradiance = st.sidebar.slider("Solar Irradiance (W/m²)", 300.0, 900.0, 550.0, 25.0)
cooling_share = st.sidebar.slider("Cooling Load Share", 0.10, 0.80, 0.35, 0.05)
cop = st.sidebar.slider("Cooling System COP", 1.5, 5.0, 3.0, 0.1)
tariff = st.sidebar.slider("Electricity Tariff (INR/kWh)", 4.0, 14.0, 8.0, 0.5)
hours_yr = st.sidebar.slider("Cooling Hours / Year", 500.0, 3000.0, 1500.0, 100.0)


# ==============================================================================
# 5. FILTER DATA & COMPUTE SIMULATION
# ==============================================================================

filtered = (
    df.copy()
    if area_choice == "All Areas"
    else df[df["location"] == area_choice].copy()
)

if filtered.empty:
    st.warning("No building records match the selected area.")
    st.stop()

delta_albedo = max(0.0, albedo_new - albedo_old)

filtered["sim_kwh_saved"] = (
    (irradiance * delta_albedo * filtered["area_m2"]) / 1000.0
    * cooling_share
    / cop
    * hours_yr
)
filtered["sim_bill_savings_inr"] = filtered["sim_kwh_saved"] * tariff
filtered["co2_avoided_kg"] = filtered["sim_kwh_saved"] * 0.716

if "priority_score_est" not in filtered.columns:
    max_area = filtered["area_m2"].max()
    filtered["priority_score_est"] = (
        filtered["area_m2"] / max_area if max_area > 0 else 0.0
    )


# ==============================================================================
# 6. TABS
# ==============================================================================

tab_overview, tab_osm, tab_satellite, tab_priority = st.tabs([
    "Overview",
    "OSM Footprints",
    "Satellite Layers (NDVI / NDBI / LST)",
    "Priority & Export",
])


# ==============================================================================
# 7. OVERVIEW TAB
# ==============================================================================

with tab_overview:
    st.subheader(f"Cool-Roof Simulation Summary — {area_choice}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Buildings Analysed", f"{len(filtered):,}")
    c2.metric("Total Roof Area", f"{filtered['area_m2'].sum():,.0f} m²")
    c3.metric("Estimated Annual Savings", f"{filtered['sim_kwh_saved'].sum() / 1000:,.2f} MWh")
    c4.metric("Estimated Bill Savings", f"₹{filtered['sim_bill_savings_inr'].sum():,.0f}")

    st.divider()
    st.subheader("Regional Comparison")

    regional_df = (
        df.groupby("location", as_index=False)
        .agg(
            buildings=("building_id", "count"),
            total_area_m2=("area_m2", "sum"),
        )
    )
    regional_df["est_mwh_saved"] = (
        (irradiance * delta_albedo * regional_df["total_area_m2"]) / 1000.0
        * cooling_share
        / cop
        * hours_yr
        / 1000.0
    )

    col_l, col_r = st.columns(2)
    with col_l:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(regional_df["location"], regional_df["est_mwh_saved"], color="#1b4f72")
        ax.set_title("Estimated Annual Electricity Saved (MWh)", fontsize=11)
        ax.set_ylabel("MWh / year")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_r:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(regional_df["location"], regional_df["buildings"], color="#2e86c1")
        ax.set_title("OSM Building Footprints by Area", fontsize=11)
        ax.set_ylabel("Building Count")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    for img_name, caption in [
        ("bengaluru_comparison.png", "Bengaluru Regional Comparison"),
        ("peenya_overview.png", "Peenya Spatial Overview"),
    ]:
        img_path = find_asset(img_name)
        if img_path is not None:
            st.image(str(img_path), caption=caption, use_container_width=True)


# ==============================================================================
# 8. OSM FOOTPRINTS TAB
# ==============================================================================

with tab_osm:
    st.subheader(f"OpenStreetMap Building Footprint Analysis — {area_choice}")
    st.caption(
        "Footprint areas in m² calculated from OpenStreetMap building polygons "
        "projected to UTM Zone 43N (EPSG:32643)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Building Footprints", f"{len(filtered):,}")
    m2.metric("Mean Footprint Area", f"{filtered['area_m2'].mean():,.1f} m²")
    m3.metric("Median Footprint Area", f"{filtered['area_m2'].median():,.1f} m²")
    m4.metric("Max Footprint Area", f"{filtered['area_m2'].max():,.0f} m²")

    bins = [0, 150, 500, 2000, np.inf]
    labels = [
        "Small Residential (<150 m²)",
        "Mid-Size (150–500 m²)",
        "Large Commercial (500–2,000 m²)",
        "Industrial / Large (>2,000 m²)",
    ]
    cat_df = filtered.copy()
    cat_df["roof_class"] = pd.cut(cat_df["area_m2"], bins=bins, labels=labels)

    size_summary = cat_df.groupby("roof_class", observed=False, as_index=False).agg(
        buildings=("building_id", "count"),
        total_area_m2=("area_m2", "sum"),
        est_mwh_saved=("sim_kwh_saved", lambda s: s.sum() / 1000.0),
    )

    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots(figsize=(6, 4))
        clipped = cat_df["area_m2"].clip(upper=cat_df["area_m2"].quantile(0.95))
        ax.hist(clipped, bins=30, color="#2874a6", edgecolor="white")
        ax.set_title("Footprint Area Distribution (Up to 95th Percentile)", fontsize=11)
        ax.set_xlabel("Area (m²)")
        ax.set_ylabel("Buildings")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(size_summary["roof_class"], size_summary["total_area_m2"] / 1e5, color="#1f618d")
        ax.set_title("Total Roof Area by Size Class (×100,000 m²)", fontsize=11)
        ax.set_xlabel("Area (×100,000 m²)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.dataframe(size_summary.round(2), use_container_width=True, hide_index=True)

    vector_files = discover_files((".geojson", ".gpkg"))
    if vector_files and HAS_GEOPANDAS:
        st.divider()
        st.subheader("Vector Footprint Geometry Preview")
        selected_vec = st.selectbox(
            "Select Local GeoJSON / GeoPackage",
            vector_files,
            format_func=lambda p: p.name,
        )
        try:
            gdf = gpd.read_file(selected_vec)
            if not gdf.empty:
                st.caption(f"Features: {len(gdf):,} | CRS: {gdf.crs}")
                fig, ax = plt.subplots(figsize=(8, 5))
                gdf.head(2500).plot(
                    ax=ax,
                    color="#2b8cbe",
                    edgecolor="#08306b",
                    linewidth=0.2,
                    alpha=0.8,
                )
                ax.set_title(f"Building Polygons — {selected_vec.name}", fontsize=11)
                ax.set_axis_off()
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        except Exception as exc:
            st.error(f"Could not load vector file `{selected_vec.name}`: {exc}")


# ==============================================================================
# 9. SATELLITE LAYERS TAB (NDVI / NDBI / LST)
# ==============================================================================

with tab_satellite:
    st.subheader("Satellite Indices & Land Surface Temperature")
    st.caption(
        "Displays preprocessed satellite GeoTIFF layers when exported into the "
        "repository. No synthetic or fabricated raster values are generated."
    )

    sub_ndvi, sub_ndbi, sub_lst = st.tabs(["NDVI", "NDBI", "LST"])
    with sub_ndvi:
        render_raster_layer("NDVI")
    with sub_ndbi:
        render_raster_layer("NDBI")
    with sub_lst:
        render_raster_layer("LST")


# ==============================================================================
# 10. PRIORITY & EXPORT TAB
# ==============================================================================

with tab_priority:
    st.subheader("High-Priority Buildings & Data Export")

    top_n = st.slider("Top Buildings to Display", 5, 50, 15, 5)
    cols = [
        "building_id",
        "location",
        "area_m2",
        "priority_score_est",
        "sim_kwh_saved",
        "sim_bill_savings_inr",
        "co2_avoided_kg",
    ]
    present_cols = [c for c in cols if c in filtered.columns]

    top_buildings = (
        filtered.sort_values("sim_kwh_saved", ascending=False)[present_cols]
        .head(top_n)
    )
    st.dataframe(top_buildings.round(2), use_container_width=True, hide_index=True)

    st.subheader("Area-Level Summary")
    area_summary = filtered.groupby("location", as_index=False).agg(
        buildings=("building_id", "count"),
        total_area_m2=("area_m2", "sum"),
        est_kwh_saved=("sim_kwh_saved", "sum"),
        est_bill_savings_inr=("sim_bill_savings_inr", "sum"),
        co2_avoided_kg=("co2_avoided_kg", "sum"),
    )
    st.dataframe(area_summary.round(2), use_container_width=True, hide_index=True)

    st.download_button(
        "Download Simulation CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="helioshield_simulation_results.csv",
        mime="text/csv",
    )


# ==============================================================================
# 11. FOOTER
# ==============================================================================

st.divider()
st.caption(
    "HelioShield | Bengaluru Cool-Roof & Urban Heat Prototype | "
    "Prototype estimates based on OSM footprints and user-adjustable parameters."
)
