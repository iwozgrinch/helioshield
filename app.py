import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Optional dependencies (never required for core simulation or GEE)
try:
    import geopandas as gpd
    GEOPANDAS_AVAILABLE = True
except ImportError:
    GEOPANDAS_AVAILABLE = False

try:
    import osmnx as ox
    OSMNX_AVAILABLE = True
except ImportError:
    OSMNX_AVAILABLE = False


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HelioShield — Bengaluru Urban Heat Intelligence",
    page_icon="🌍",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent if APP_DIR.name == "scripts" else APP_DIR

SEARCH_BASES = [APP_DIR, REPO_ROOT]
ASSET_SUBDIRS = [
    "",
    "data",
    "data/processed",
    "data/raw",
    "outputs",
    "outputs/maps",
    "outputs/reports",
    "scripts",
]

AREA_QUERIES = {
    "Peenya": "Peenya Industrial Area, Bengaluru, India",
    "Whitefield": "Whitefield, Bengaluru, India",
    "Electronic City": "Electronic City, Bengaluru, India",
    "HSR Layout": "HSR Layout, Bengaluru, India",
}

st.title("🌍 HelioShield")
st.subheader("AI-Driven Urban Heat Intelligence & Cool-Roof Simulation (Bengaluru)")
st.caption(
    "OpenStreetMap building footprints + physics-informed cool-roof simulation prototype "
    "(no Google Earth Engine required; estimates are model projections, not metered data)."
)
st.divider()


# ============================================================
# 2. FILE & DATA HELPERS
# ============================================================

def find_file(filename: str) -> Path | None:
    for base in SEARCH_BASES:
        for sub in ASSET_SUBDIRS:
            candidate = (base / sub / filename) if sub else (base / filename)
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


def discover_vector_files() -> list[Path]:
    found = []
    patterns = ["*.geojson", "*.gpkg"]
    for base in SEARCH_BASES:
        if not base.exists():
            continue
        for pat in patterns:
            for p in base.rglob(pat):
                if any(part.startswith(".") for part in p.parts):
                    continue
                found.append(p)
    return sorted(set(found))


@st.cache_data(show_spinner="Loading building dataset...")
def load_buildings_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(show_spinner="Fetching OpenStreetMap building footprints...")
def fetch_osm_footprints(place_query: str):
    gdf = ox.features_from_place(place_query, tags={"building": True})
    if gdf.empty:
        return None
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()
    if gdf.empty:
        return None
    # Project to UTM Zone 43N (Bengaluru) for accurate m² area
    gdf_utm = gdf.to_crs(epsg=32643)
    gdf_utm["area_m2"] = gdf_utm.geometry.area
    return gdf_utm.to_crs(epsg=4326)


def plot_footprints_gdf(gdf, title_text: str):
    fig, ax = plt.subplots(figsize=(10, 6))
    gdf.plot(
        ax=ax,
        color="#2b8cbe",
        edgecolor="#08306b",
        linewidth=0.2,
        alpha=0.8,
    )
    ax.set_title(title_text, fontsize=13)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linestyle="--", alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 3. LOAD MAIN CSV DATASET
# ============================================================

csv_path = find_file("bengaluru_4areas_sim.csv")
if csv_path is None:
    st.error(
        "Could not find `bengaluru_4areas_sim.csv`. "
        "Place it in your repo root or `data/processed/bengaluru_4areas_sim.csv`."
    )
    st.stop()

df = load_buildings_csv(str(csv_path))

required_cols = {"location", "area_m2", "building_id"}
missing_cols = sorted(required_cols - set(df.columns))
if missing_cols:
    st.error(f"Dataset is missing required columns: {missing_cols}")
    st.stop()

df = df.copy()
df["area_m2"] = pd.to_numeric(df["area_m2"], errors="coerce")
df = df.dropna(subset=["location", "area_m2"])
df = df[df["area_m2"] > 0]


# ============================================================
# 4. SIDEBAR — SIMULATION CONTROLS
# ============================================================

st.sidebar.title("🌍 HelioShield Controls")
st.sidebar.header("Study Area")

available_regions = sorted(df["location"].unique().tolist())
area_choice = st.sidebar.selectbox(
    "Select Bengaluru Region",
    ["All Areas"] + available_regions,
)

st.sidebar.divider()
st.sidebar.header("Cool-Roof Simulation Assumptions")

albedo_new = st.sidebar.slider("Proposed Cool-Roof Albedo", 0.30, 0.90, 0.70, 0.05)
albedo_old = st.sidebar.slider("Assumed Baseline Albedo", 0.05, 0.50, 0.20, 0.05)
irradiance = st.sidebar.slider("Solar Irradiance (W/m²)", 300.0, 900.0, 550.0, 25.0)
cooling_share = st.sidebar.slider("Cooling Load Share", 0.10, 0.80, 0.35, 0.05)
cop = st.sidebar.slider("Cooling System COP", 1.5, 5.0, 3.0, 0.1)
tariff = st.sidebar.slider("Electricity Tariff (INR/kWh)", 4.0, 14.0, 8.0, 0.5)
hours_yr = st.sidebar.slider("Cooling Hours / Year", 500.0, 3000.0, 1500.0, 100.0)


# ============================================================
# 5. FILTER & RUN COOL-ROOF SIMULATION
# ============================================================

filtered = (
    df.copy()
    if area_choice == "All Areas"
    else df[df["location"] == area_choice].copy()
)

if filtered.empty:
    st.warning("No building records found for the selected area.")
    st.stop()

delta_albedo = max(0.0, albedo_new - albedo_old)

# Annual electricity saved (kWh) and bill savings (INR)
filtered["sim_kwh_saved"] = (
    (irradiance * delta_albedo * filtered["area_m2"]) / 1000.0
    * cooling_share
    / cop
    * hours_yr
)
filtered["sim_bill_savings_inr"] = filtered["sim_kwh_saved"] * tariff

# Fallback priority score if not precomputed in CSV
if "priority_score_est" not in filtered.columns:
    max_area = filtered["area_m2"].max()
    filtered["priority_score_est"] = (
        filtered["area_m2"] / max_area if max_area > 0 else 0.0
    )


# ============================================================
# 6. TABS (NO GEE REQUIRED)
# ============================================================

overview_tab, osm_tab, priority_tab = st.tabs([
    "🏠 Overview",
    "🏢 OSM Building Footprints",
    "📊 Priority & Export",
])


# ============================================================
# 7. OVERVIEW TAB
# ============================================================

with overview_tab:
    st.header("Bengaluru Cool-Roof Simulation Overview")
    st.caption(
        "Prototype savings estimates based on OpenStreetMap footprint areas "
        "and your sidebar assumptions."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Buildings Analysed", f"{len(filtered):,}")
    c2.metric("Total Footprint Area", f"{filtered['area_m2'].sum():,.0f} m²")
    c3.metric("Est. Annual Savings", f"{filtered['sim_kwh_saved'].sum() / 1000:,.2f} MWh")
    c4.metric("Est. Bill Savings", f"₹{filtered['sim_bill_savings_inr'].sum():,.0f}")

    st.divider()
    st.subheader("Regional Comparison")

    regional_agg = (
        df.groupby("location", as_index=False)
        .agg(
            buildings=("building_id", "count"),
            total_area_m2=("area_m2", "sum"),
        )
    )
    regional_agg["est_mwh_saved"] = (
        (irradiance * delta_albedo * regional_agg["total_area_m2"]) / 1000.0
        * cooling_share
        / cop
        * hours_yr
        / 1000.0
    )

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(regional_agg["location"], regional_agg["est_mwh_saved"], color="#1f77b4")
        ax.set_title("Estimated Annual Savings by Area (MWh)")
        ax.set_ylabel("MWh / year")
        plt.xticks(rotation=20)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_chart2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(regional_agg["location"], regional_agg["buildings"], color="#2ca02c")
        ax.set_title("Building Footprints by Area")
        ax.set_ylabel("Count")
        plt.xticks(rotation=20)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Optional pre-generated PNG maps if present in repo
    for img_name, cap in [
        ("bengaluru_comparison.png", "Saved Regional Comparison Chart"),
        ("peenya_overview.png", "Peenya Footprint Overview"),
    ]:
        img_path = find_file(img_name)
        if img_path is not None:
            st.image(str(img_path), caption=cap, use_container_width=True)


# ============================================================
# 8. OSM BUILDING FOOTPRINTS TAB (NO GEE NEEDED)
# ============================================================

with osm_tab:
    st.header("OpenStreetMap (OSM) Building Footprints")
    st.write(
        "View building footprint geometry from local GeoJSON/GeoPackage files "
        "or query OpenStreetMap directly without Google Earth Engine."
    )

    vector_files = discover_vector_files()
    if vector_files and GEOPANDAS_AVAILABLE:
        selected_vec = st.selectbox(
            "Select Local Footprint File",
            vector_files,
            format_func=lambda p: p.name,
        )
        try:
            gdf_local = gpd.read_file(selected_vec)
            if not gdf_local.empty:
                st.metric("Polygons in File", f"{len(gdf_local):,}")
                plot_footprints_gdf(
                    gdf_local.head(3000),
                    f"OSM Footprints: {selected_vec.name}",
                )
            else:
                st.warning("Selected file has 0 features.")
        except Exception as e:
            st.error(f"Could not read {selected_vec.name}: {e}")
    else:
        st.info(
            "No local `.geojson`/`.gpkg` file detected (or `geopandas` not installed). "
            "You can still fetch live OSM footprints below or inspect the CSV footprints."
        )

    st.divider()
    st.subheader("Live OSM Footprint Lookup (Optional)")

    osm_area = st.selectbox(
        "Choose Bengaluru Locality for Live OSM Query",
        list(AREA_QUERIES.keys()),
    )

    if st.button("Fetch OSM Building Footprints"):
        if not (GEOPANDAS_AVAILABLE and OSMNX_AVAILABLE):
            st.warning(
                "Live OSM fetch requires `geopandas` and `osmnx` in `requirements.txt`. "
                "Your CSV simulation tab works without them."
            )
        else:
            try:
                gdf_osm = fetch_osm_footprints(AREA_QUERIES[osm_area])
                if gdf_osm is not None and not gdf_osm.empty:
                    m1, m2 = st.columns(2)
                    m1.metric("OSM Polygons Found", f"{len(gdf_osm):,}")
                    m2.metric("Total Footprint Area", f"{gdf_osm['area_m2'].sum():,.0f} m²")
                    plot_footprints_gdf(
                        gdf_osm.head(2500),
                        f"OSM Building Footprints — {osm_area}",
                    )
                else:
                    st.warning(f"No building polygons returned by OSM for {osm_area}.")
            except Exception as e:
                st.error(f"OSM query failed (network/Overpass limit): {e}")


# ============================================================
# 9. PRIORITY & EXPORT TAB
# ============================================================

with priority_tab:
    st.header("Priority Buildings & Export")

    top_n = st.slider("Top Buildings to Show", 5, 50, 15, 5)
    display_cols = [
        "building_id",
        "location",
        "area_m2",
        "priority_score_est",
        "sim_kwh_saved",
        "sim_bill_savings_inr",
    ]
    existing_cols = [c for c in display_cols if c in filtered.columns]

    top_df = filtered.sort_values("sim_kwh_saved", ascending=False)[existing_cols].head(top_n)
    st.dataframe(top_df.round(2), use_container_width=True, hide_index=True)

    st.subheader("Area Summary")
    summary_df = (
        filtered.groupby("location", as_index=False)
        .agg(
            buildings=("building_id", "count"),
            total_area_m2=("area_m2", "sum"),
            est_kwh_saved=("sim_kwh_saved", "sum"),
            est_bill_savings_inr=("sim_bill_savings_inr", "sum"),
        )
    )
    st.dataframe(summary_df.round(2), use_container_width=True, hide_index=True)

    st.download_button(
        "Download Simulation CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="helioshield_simulation_results.csv",
        mime="text/csv",
    )


# ============================================================
# 10. FOOTER
# ============================================================

st.divider()
st.caption(
    "HelioShield | OpenStreetMap + Cool-Roof Simulation Prototype | "
    "No GEE credentials required."
)
