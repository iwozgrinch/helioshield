
import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="HelioShield — Bengaluru Cool-Roof Prototype",
    layout="wide"
)

st.title("HelioShield: Bengaluru Cool-Roof & Urban Heat Prototype")
st.caption(
    "Prototype estimates only: uses OpenStreetMap building footprints and assumed "
    "reference parameters—not direct satellite thermal measurements or metered bills."
)

# All uploaded project files are in the repository root
PROJECT_DIR = Path(__file__).resolve().parent

# Load main dataset
csv_file = PROJECT_DIR / "bengaluru_4areas_sim.csv"

if not csv_file.exists():
    st.error("Could not find bengaluru_4areas_sim.csv in the repository.")
    st.stop()

df = pd.read_csv(csv_file)

# Sidebar controls
st.sidebar.header("Simulation Assumptions (Prototype)")

area_choice = st.sidebar.selectbox(
    "Study Area",
    ["All Areas"] + sorted(df["location"].dropna().unique().tolist())
)

albedo_new = st.sidebar.slider("Proposed Cool-Roof Albedo", 0.30, 0.90, 0.70, 0.05)
albedo_old = st.sidebar.slider("Assumed Baseline Albedo", 0.05, 0.50, 0.20, 0.05)
irradiance = st.sidebar.slider("Solar Irradiance (W/m²)", 300.0, 900.0, 550.0, 25.0)
cooling_share = st.sidebar.slider("Cooling Load Share", 0.10, 0.80, 0.35, 0.05)
cop = st.sidebar.slider("Cooling System COP", 1.5, 5.0, 3.0, 0.1)
tariff = st.sidebar.slider("Electricity Tariff (INR/kWh)", 4.0, 14.0, 8.0, 0.5)
hours_yr = st.sidebar.slider("Cooling Hours / Year", 500.0, 3000.0, 1500.0, 100.0)

# Filter data
filtered = (
    df.copy()
    if area_choice == "All Areas"
    else df[df["location"] == area_choice].copy()
)

# Calculate prototype estimates
delta_albedo = max(0.0, albedo_new - albedo_old)

filtered["sim_kwh_saved"] = (
    ((irradiance * delta_albedo * filtered["area_m2"]) / 1000.0)
    * cooling_share
    / cop
    * hours_yr
)

filtered["sim_bill_savings_inr"] = filtered["sim_kwh_saved"] * tariff

# Dashboard metrics
col1, col2, col3 = st.columns(3)

col1.metric("Buildings Shown", f"{len(filtered):,}")
col2.metric("Total Footprint Area", f"{filtered['area_m2'].sum():,.0f} m²")
col3.metric(
    "Est. Annual Savings",
    f"{filtered['sim_kwh_saved'].sum()/1000:,.1f} MWh/yr"
)

# Priority buildings
st.subheader("Top Priority Buildings (By Footprint Area Prototype)")

top_n = st.slider("Rows to display", 5, 50, 10, 5)

st.dataframe(
    filtered.sort_values("sim_kwh_saved", ascending=False)[
        [
            "building_id",
            "location",
            "area_m2",
            "sim_kwh_saved",
            "sim_bill_savings_inr",
            "priority_score_est"
        ]
    ].head(top_n).round(2),
    use_container_width=True,
)

# Display maps from repository root
for img_name, caption in [
    (
        "bengaluru_comparison.png",
        "Estimated Annual Electricity Saved by Study Area (Prototype)"
    ),
    (
        "peenya_overview.png",
        "Peenya Footprints & Area Distribution"
    ),
]:
    img_path = PROJECT_DIR / img_name

    if img_path.exists():
        st.image(str(img_path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Map image not found: {img_name}")
