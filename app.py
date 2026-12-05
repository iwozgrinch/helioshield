import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="HelioShield — Bengaluru Cool-Roof Prototype", layout="wide")

st.title("HelioShield: Bengaluru Cool-Roof & Urban Heat Prototype")
st.caption(
    "Prototype estimates only: uses OpenStreetMap building footprints and assumed "
    "reference parameters—not direct satellite thermal measurements or metered bills."
)

script_dir = Path(__file__).resolve().parent
candidate_csvs = [
    script_dir.parent / "data/processed/bengaluru_4areas_sim.csv",
    Path("/content/helioShield_project/data/processed/bengaluru_4areas_sim.csv"),
    Path("/content/drive/MyDrive/HelioShield/data/processed/bengaluru_4areas_sim.csv"),
]
csv_file = next((p for p in candidate_csvs if p.exists()), None)

if csv_file is None:
    st.error("Could not find bengaluru_4areas_sim.csv. Run the notebook simulation cell first.")
    st.stop()

df = pd.read_csv(csv_file)

st.sidebar.header("Simulation Assumptions (Prototype)")
area_choice = st.sidebar.selectbox("Study Area", ["All Areas"] + sorted(df["location"].dropna().unique().tolist()))
albedo_new = st.sidebar.slider("Proposed Cool-Roof Albedo", 0.30, 0.90, 0.70, 0.05)
albedo_old = st.sidebar.slider("Assumed Baseline Albedo", 0.05, 0.50, 0.20, 0.05)
irradiance = st.sidebar.slider("Solar Irradiance (W/m²)", 300.0, 900.0, 550.0, 25.0)
cooling_share = st.sidebar.slider("Cooling Load Share", 0.10, 0.80, 0.35, 0.05)
cop = st.sidebar.slider("Cooling System COP", 1.5, 5.0, 3.0, 0.1)
tariff = st.sidebar.slider("Electricity Tariff (INR/kWh)", 4.0, 14.0, 8.0, 0.5)
hours_yr = st.sidebar.slider("Cooling Hours / Year", 500.0, 3000.0, 1500.0, 100.0)

filtered = df if area_choice == "All Areas" else df[df["location"] == area_choice].copy()
delta_albedo = max(0.0, albedo_new - albedo_old)

filtered["sim_kwh_saved"] = (
    ((irradiance * delta_albedo * filtered["area_m2"]) / 1000.0)
    * cooling_share
    / cop
    * hours_yr
)
filtered["sim_bill_savings_inr"] = filtered["sim_kwh_saved"] * tariff

col1, col2, col3 = st.columns(3)
col1.metric("Buildings Shown", f"{len(filtered):,}")
col2.metric("Total Footprint Area", f"{filtered['area_m2'].sum():,.0f} m²")
col3.metric("Est. Annual Savings", f"{filtered['sim_kwh_saved'].sum()/1000:,.1f} MWh/yr")

st.subheader("Top Priority Buildings (By Footprint Area Prototype)")
top_n = st.slider("Rows to display", 5, 50, 10, 5)
st.dataframe(
    filtered.sort_values("sim_kwh_saved", ascending=False)[
        ["building_id", "location", "area_m2", "sim_kwh_saved", "sim_bill_savings_inr", "priority_score_est"]
    ].head(top_n).round(2),
    use_container_width=True,
)

for img_name, caption in [
    ("bengaluru_comparison.png", "Estimated Annual Electricity Saved by Study Area (Prototype)"),
    ("peenya_overview.png", "Peenya Footprints & Area Distribution"),
]:
    img_candidates = [
        script_dir.parent / "outputs/maps" / img_name,
        Path("/content/helioShield_project/outputs/maps") / img_name,
        Path("/content/drive/MyDrive/HelioShield/outputs/maps") / img_name,
    ]
    img_path = next((p for p in img_candidates if p.exists()), None)
    if img_path:
        st.image(str(img_path), caption=caption, use_container_width=True)
