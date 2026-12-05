import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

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
    "",
    "data",
    "data/processed",
    "data/raw",
    "outputs",
    "outputs/maps",
    "outputs/reports",
    "scripts",
]

st.title("HelioShield")
st.markdown(
    "**AI-Driven Urban Heat Intelligence & Cool-Roof Simulation — Bengaluru**"
)
st.caption(
    "Built on OpenStreetMap building footprints and physics-informed thermal modeling. "
    "Outputs represent prototype simulation estimates."
)
st.divider()


# ============================================================
# 2. DATA LOADING
# ============================================================

def find_file(filename: str) -> Path | None:
    for base in SEARCH_BASES:
        for sub in ASSET_SUBDIRS:
            candidate = (base / sub / filename) if sub else (base / filename)
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


@st.cache_data(show_spinner=False)
def load_buildings_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


csv_path = find_file("bengaluru_4areas_sim.csv")
if csv_path is None:
    st.error(
        "Dataset `bengaluru_4areas_sim.csv` was not found in the repository."
    )
    st.stop()

df = load_buildings_csv(str(csv_path)).copy()
df["area_m2"] = pd.to_numeric(df["area_m2"], errors="coerce")
df = df.dropna(subset=["location", "area_m2"])
df = df[df["area_m2"] > 0]


# ============================================================
# 3. SIDEBAR CONTROLS
# ============================================================

st.sidebar.header("HelioShield Controls")
st.sidebar.subheader("Study Area")

available_regions = sorted(df["location"].unique().tolist())
area_choice = st.sidebar.selectbox(
    "Select Bengaluru Region",
    ["All Areas"] + available_regions,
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


# ============================================================
# 4. SIMULATION ENGINE
# ============================================================

filtered = (
    df.copy()
    if area_choice == "All Areas"
    else df[df["location"] == area_choice].copy()
)

if filtered.empty:
    st.warning("No building records available for the selected region.")
    st.stop()

delta_albedo = max(0.0, albedo_new - albedo_old)

filtered["sim_kwh_saved"] = (
    (irradiance * delta_albedo * filtered["area_m2"]) / 1000.0
    * cooling_share
    / cop
    * hours_yr
)
filtered["sim_bill_savings_inr"] = filtered["sim_kwh_saved"] * tariff
filtered["co2_avoided_kg"] = filtered["sim_kwh_saved"] * 0.716  # CEA grid factor

if "priority_score_est" not in filtered.columns:
    max_area = filtered["area_m2"].max()
    filtered["priority_score_est"] = (
        filtered["area_m2"] / max_area if max_area > 0 else 0.0
    )


# ============================================================
# 5. NAVIGATION TABS
# ============================================================

overview_tab, osm_tab, priority_tab = st.tabs([
    "Overview",
    "OSM Building Footprints",
    "Priority & Export",
])


# ============================================================
# 6. OVERVIEW TAB
# ============================================================

with overview_tab:
    st.subheader(f"Simulation Summary — {area_choice}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Buildings Analysed", f"{len(filtered):,}")
    c2.metric("Total Roof Area", f"{filtered['area_m2'].sum():,.0f} m²")
    c3.metric("Annual Energy Saved", f"{filtered['sim_kwh_saved'].sum() / 1000:,.2f} MWh")
    c4.metric("Annual Bill Savings", f"₹{filtered['sim_bill_savings_inr'].sum():,.0f}")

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

    col_left, col_right = st.columns(2)

    with col_left:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(regional_agg["location"], regional_agg["est_mwh_saved"], color="#1b4f72")
        ax.set_title("Estimated Annual Savings by Region (MWh)", fontsize=11)
        ax.set_ylabel("MWh / year")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(regional_agg["location"], regional_agg["total_area_m2"] / 1e6, color="#2e86c1")
        ax.set_title("Total Roof Footprint Area by Region (Million m²)", fontsize=11)
        ax.set_ylabel("Million m²")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.xticks(rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    for img_name, cap in [
        ("bengaluru_comparison.png", "Saved Regional Comparison"),
        ("peenya_overview.png", "Peenya Spatial Footprint Overview"),
    ]:
        img_path = find_file(img_name)
        if img_path is not None:
            st.image(str(img_path), caption=cap, use_container_width=True)


# ============================================================
# 7. OSM BUILDING FOOTPRINTS TAB
# ============================================================

with osm_tab:
    st.subheader(f"OpenStreetMap Footprint Profile — {area_choice}")
    st.caption(
        "Derived from OpenStreetMap building polygons reprojected to UTM Zone 43N (EPSG:32643)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mapped Footprints", f"{len(filtered):,}")
    m2.metric("Mean Roof Area", f"{filtered['area_m2'].mean():,.1f} m²")
    m3.metric("Median Roof Area", f"{filtered['area_m2'].median():,.1f} m²")
    m4.metric("Largest Footprint", f"{filtered['area_m2'].max():,.0f} m²")

    st.divider()

    # Categorize roofs by footprint size for cool-roof deployment planning
    bins = [0, 150, 500, 2000, np.inf]
    labels = [
        "Small Residential (<150 m²)",
        "Mid-Size / Commercial (150–500 m²)",
        "Large Commercial (500–2,000 m²)",
        "Industrial / Warehouse (>2,000 m²)",
    ]
    filtered["roof_category"] = pd.cut(filtered["area_m2"], bins=bins, labels=labels)

    cat_summary = (
        filtered.groupby("roof_category", observed=False, as_index=False)
        .agg(
            building_count=("building_id", "count"),
            total_area_m2=("area_m2", "sum"),
            est_mwh_saved=("sim_kwh_saved", lambda x: x.sum() / 1000.0),
        )
    )

    col_a, col_b = st.columns(2)

    with col_a:
        fig, ax = plt.subplots(figsize=(6, 4))
        clipped = filtered["area_m2"].clip(upper=filtered["area_m2"].quantile(0.95))
        ax.hist(clipped, bins=30, color="#2874a6", edgecolor="white")
        ax.set_title("Roof Footprint Size Distribution (95th Percentile)", fontsize=11)
        ax.set_xlabel("Footprint Area (m²)")
        ax.set_ylabel("Number of Buildings")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(cat_summary["roof_category"], cat_summary["total_area_m2"] / 1e5, color="#1f618d")
        ax.set_title("Total Roof Area by Building Class (100k m²)", fontsize=11)
        ax.set_xlabel("Area (× 100,000 m²)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Footprint Breakdown by Building Class")
    st.dataframe(cat_summary.round(2), use_container_width=True, hide_index=True)


# ============================================================
# 8. PRIORITY & EXPORT TAB
# ============================================================

with priority_tab:
    st.subheader("High-Priority Rooftops & Data Export")

    top_n = st.slider("Number of Top Buildings to Display", 5, 50, 15, 5)
    display_cols = [
        "building_id",
        "location",
        "area_m2",
        "priority_score_est",
        "sim_kwh_saved",
        "sim_bill_savings_inr",
        "co2_avoided_kg",
    ]
    existing_cols = [c for c in display_cols if c in filtered.columns]

    top_df = filtered.sort_values("sim_kwh_saved", ascending=False)[existing_cols].head(top_n)
    st.dataframe(top_df.round(2), use_container_width=True, hide_index=True)

    st.subheader("Regional Summary Table")
    summary_df = (
        filtered.groupby("location", as_index=False)
        .agg(
            buildings=("building_id", "count"),
            total_area_m2=("area_m2", "sum"),
            est_kwh_saved=("sim_kwh_saved", "sum"),
            est_bill_savings_inr=("sim_bill_savings_inr", "sum"),
            co2_avoided_kg=("co2_avoided_kg", "sum"),
        )
    )
    st.dataframe(summary_df.round(2), use_container_width=True, hide_index=True)

    st.download_button(
        "Download Simulation Results (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="helioshield_simulation_results.csv",
        mime="text/csv",
    )


# ============================================================
# 9. FOOTER
# ============================================================

st.divider()
st.caption(
    "HelioShield | Bengaluru Urban Heat Intelligence & Cool-Roof Simulation Prototype"
)
