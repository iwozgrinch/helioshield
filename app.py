
from pathlib import Path
from io import BytesIO
import json
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import rasterio
import streamlit as st
import pydeck as pdk
import plotly.express as px

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, Image as PDFImage, PageBreak, HRFlowable
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HelioShield | Bengaluru Urban Heat Analysis",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

REGIONS = {
    "Peenya": "peenya",
    "Whitefield": "whitefield",
    "HSR Layout": "hsr_layout",
    "Electronic City": "electronic_city",
}

REGIONAL_AUDIT_ORDER = list(REGIONS.items())

SCENARIOS = {
    "Conservative": "conservative",
    "Expected": "expected",
    "Optimistic": "optimistic",
}

PRIORITY_COLORS = {
    "Very High": [190, 65, 65, 200],
    "High": [218, 137, 65, 200],
    "Moderate": [218, 184, 91, 200],
    "Low": [94, 151, 119, 200],
    "Not Assessed": [120, 120, 120, 160],
}

PLOT_COLORS = {
    "Very High": "#be4141",
    "High": "#da8941",
    "Moderate": "#dab85b",
    "Low": "#5e9777",
    "Not Assessed": "#999999",
}

QUALITY_COLORS = {
    "High": "#5e9777",
    "Moderate": "#dab85b",
    "Low": "#be4141",
    "Not Available": "#999999",
}

plt.switch_backend("Agg")


# ============================================================
# 2. DASHBOARD STYLING
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background-color: #f5f7f8;
        color: #243442;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif;
        color: #183447;
        letter-spacing: -0.5px;
    }

    h1 {
        font-size: 2.15rem !important;
        font-weight: 800 !important;
    }

    h2 {
        font-size: 1.4rem !important;
        font-weight: 700 !important;
    }

    h3 {
        font-size: 1.05rem !important;
        font-weight: 700 !important;
    }

    p, label, span {
        color: #435565;
    }

    [data-testid="stSidebar"] {
        background-color: #edf1f3;
        border-right: 1px solid #dce3e7;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #183447;
    }

    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e0e7eb;
        border-radius: 9px;
        padding: 18px 20px;
        box-shadow: 0 1px 2px rgba(20,45,60,0.03);
    }

    [data-testid="stMetricLabel"] {
        color: #657784;
        font-size: 0.83rem;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #183447;
        font-family: 'Manrope', sans-serif;
        font-size: 1.65rem;
        font-weight: 700;
    }

    .page-header {
        background: #183447;
        padding: 27px 32px;
        border-radius: 10px;
        margin-bottom: 24px;
    }

    .page-header h1 {
        color: #ffffff !important;
        margin: 0;
        font-size: 2rem !important;
    }

    .page-header p {
        color: #d4e0e7 !important;
        margin: 7px 0 0 0;
        font-size: 0.96rem;
    }

    .eyebrow {
        color: #78b6b0;
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 7px;
    }

    .section-description {
        color: #71818c;
        font-size: 0.88rem;
        margin-top: -8px;
        margin-bottom: 18px;
    }

    .section-divider {
        border-top: 1px solid #dfe6e9;
        margin: 30px 0;
    }

    .legend-item {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.84rem;
        color: #435565;
    }

    .legend-dot {
        height: 11px;
        width: 11px;
        border-radius: 3px;
        display: inline-block;
    }

    .footer {
        border-top: 1px solid #dfe6e9;
        padding-top: 20px;
        margin-top: 35px;
        color: #7a8992;
        font-size: 0.8rem;
        text-align: center;
        line-height: 1.8;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #e0e7eb;
        border-radius: 8px;
    }

    button[kind="primary"] {
        background-color: #287c78;
        border-color: #287c78;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. COMMON HELPERS
# ============================================================

def safe_float(value, default=None):
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def format_number(value, decimals=2):
    if value is None:
        return "N/A"

    try:
        if pd.isna(value):
            return "N/A"
    except (TypeError, ValueError):
        pass

    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def normalize_quality(series):
    return (
        series.fillna("Not Available")
        .astype(str)
        .str.strip()
        .str.title()
        .replace({
            "Nan": "Not Available",
            "None": "Not Available",
            "Not Assessed": "Not Available",
            "": "Not Available",
        })
    )


def get_region_files(region):
    if region == "peenya":
        base_raw = BASE_DIR / "data/raw/buildings"
        base_processed = BASE_DIR / "data/processed"
    else:
        base_raw = BASE_DIR / "data/raw" / region
        base_processed = BASE_DIR / "data/processed" / region

    return {
        "buildings": base_raw / f"{region}_buildings.geojson",
        "indicators": base_processed / f"{region}_building_indicators.csv",
        "priorities": base_processed / f"{region}_building_priorities.csv",
        "financial": base_processed / f"{region}_financial_analysis.csv",
        "carbon": base_processed / f"{region}_carbon_analysis.csv",
    }


def validate_columns(data, required, dataset_name):
    missing = [column for column in required if column not in data.columns]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: "
            + ", ".join(missing)
        )


# ============================================================
# 4. MAIN DATA LOADING
# ============================================================

@st.cache_data(show_spinner="Loading regional building data...", max_entries=4)
def load_data(region):

    files = get_region_files(region)

    for key in ("buildings", "priorities"):
        if not files[key].exists():
            raise FileNotFoundError(
                f"Required {key} file not found: {files[key]}"
            )

    buildings = gpd.read_file(files["buildings"])
    priorities = pd.read_csv(files["priorities"])

    if buildings.empty or priorities.empty:
        raise ValueError("Building or priority dataset is empty.")

    validate_columns(
        priorities,
        ["building_id", "priority_score"],
        "Priority dataset"
    )

    # Peenya uses a verified positional alignment based on area.
    if region == "peenya":

        if not files["indicators"].exists():
            raise FileNotFoundError(
                f"Peenya indicator file not found: {files['indicators']}"
            )

        validate_columns(
            buildings,
            ["footprint_area_m2"],
            "Peenya building dataset"
        )

        indicators = pd.read_csv(files["indicators"])

        validate_columns(
            indicators,
            ["building_id", "building_area_m2"],
            "Peenya indicator dataset"
        )

        if len(buildings) != len(indicators):
            raise ValueError(
                "Peenya building and indicator record counts differ."
            )

        geo_areas = pd.to_numeric(
            buildings["footprint_area_m2"],
            errors="coerce"
        ).to_numpy()

        indicator_areas = pd.to_numeric(
            indicators["building_area_m2"],
            errors="coerce"
        ).to_numpy()

        matches = np.isclose(
            geo_areas,
            indicator_areas,
            rtol=1e-9,
            atol=1e-6,
            equal_nan=False
        )

        if not matches.all():
            raise ValueError(
                "Peenya building ID alignment validation failed."
            )

        buildings = buildings.reset_index(drop=True)
        buildings["building_id"] = (
            indicators["building_id"].astype(str).to_numpy()
        )

    else:
        validate_columns(
            buildings,
            ["building_id"],
            f"{region} building dataset"
        )

    buildings["building_id"] = buildings["building_id"].astype(str)
    priorities["building_id"] = priorities["building_id"].astype(str)

    if buildings["building_id"].duplicated().any():
        raise ValueError("Duplicate building IDs in GeoJSON.")

    if priorities["building_id"].duplicated().any():
        raise ValueError("Duplicate building IDs in priority dataset.")

    if "priority_category" not in priorities.columns:
        raise ValueError(
            "Priority dataset has no priority_category column."
        )

    if "quality_class" in priorities.columns:
        priorities["data_quality"] = priorities["quality_class"]
    elif "data_quality" not in priorities.columns:
        priorities["data_quality"] = "Not Available"

    priorities["data_quality"] = normalize_quality(
        priorities["data_quality"]
    )

    merged = buildings.merge(
        priorities,
        on="building_id",
        how="left",
        validate="one_to_one"
    )

    # Merge optional financial and carbon data.
    for key in ("financial", "carbon"):

        path = files[key]

        if not path.exists():
            continue

        extra = pd.read_csv(path)

        validate_columns(
            extra,
            ["building_id"],
            f"{key.title()} dataset"
        )

        extra["building_id"] = extra["building_id"].astype(str)

        if extra["building_id"].duplicated().any():
            raise ValueError(
                f"Duplicate building IDs in {key} dataset."
            )

        merged = merged.merge(
            extra,
            on="building_id",
            how="left",
            validate="one_to_one",
            suffixes=("", f"_{key}")
        )

    # Create safe optional indicator columns.
    for column in [
        "priority_score",
        "mean_lst_c",
        "mean_ndvi",
        "mean_ndbi",
        "building_area_m2",
    ]:
        if column not in merged.columns:
            merged[column] = np.nan

    for column in [
        "priority_score",
        "mean_lst_c",
        "mean_ndvi",
        "mean_ndbi",
        "building_area_m2",
    ]:
        merged[column] = pd.to_numeric(
            merged[column],
            errors="coerce"
        )

    if merged["priority_score"].notna().sum() == 0:
        raise ValueError("No valid priority scores were found.")

    merged["priority_category"] = (
        merged["priority_category"]
        .fillna("Not Assessed")
        .astype(str)
        .str.strip()
        .str.title()
    )

    merged["data_quality"] = normalize_quality(
        merged["data_quality"]
    )

    if merged.crs is None:
        raise ValueError("Building geometry has no CRS.")

    merged = merged[
        merged.geometry.notna() & ~merged.geometry.is_empty
    ].copy()

    if merged.empty:
        raise ValueError("No valid building geometries were found.")

    # Simplification is performed in metres.
    merged = merged.to_crs(epsg=32643)

    merged["geometry"] = merged.geometry.simplify(
        tolerance=2.0,
        preserve_topology=True
    )

    merged = merged.to_crs(epsg=4326)

    merged["fill_color"] = (
        merged["priority_category"].map(PRIORITY_COLORS)
    )

    merged["fill_color"] = merged["fill_color"].apply(
        lambda value: (
            value if isinstance(value, list)
            else PRIORITY_COLORS["Not Assessed"]
        )
    )

    return merged


# ============================================================
# 5. MAP DATA PREPARATION
# ============================================================

@st.cache_data(show_spinner="Preparing building map...", max_entries=8)
def prepare_map_data(
    region,
    priority_min,
    priority_max,
    lst_min,
    lst_max,
    allowed_quality
):

    geo = load_data(region)

    mask = (
        geo["priority_score"].between(priority_min, priority_max)
        & geo["data_quality"].isin(list(allowed_quality))
    )

    # Missing thermal observations should not cause a crash.
    if geo["mean_lst_c"].notna().any():
        mask &= geo["mean_lst_c"].between(lst_min, lst_max)

    map_columns = [
        "building_id",
        "priority_category",
        "priority_score",
        "data_quality",
        "mean_lst_c",
        "mean_ndvi",
        "mean_ndbi",
        "fill_color",
        "geometry",
    ]

    map_gdf = geo.loc[
        mask,
        [column for column in map_columns if column in geo.columns]
    ].copy()

    map_gdf = map_gdf[
        map_gdf.geometry.notna()
        & ~map_gdf.geometry.is_empty
    ]

    if map_gdf.empty:
        return None, None, 0

    bounds = map_gdf.total_bounds.tolist()

    geojson_data = json.loads(
        map_gdf.to_json(drop_id=True, na="null")
    )

    return geojson_data, bounds, len(map_gdf)


# ============================================================
# 6. SIDEBAR
# ============================================================

st.sidebar.markdown(
    """
    <div style="padding:8px 0 18px 0;">
        <div style="font-size:1.35rem;font-weight:800;
        color:#183447;font-family:Manrope;">
            HELIOSHIELD
        </div>
        <div style="font-size:0.78rem;color:#71818c;">
            URBAN HEAT INTELLIGENCE
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()
st.sidebar.markdown("### Study area")

region_label = st.sidebar.selectbox(
    "Select Bengaluru region",
    options=list(REGIONS.keys())
)

region = REGIONS[region_label]

st.sidebar.caption("Bengaluru, Karnataka, India")
st.sidebar.divider()

try:
    geo = load_data(region)
    df = pd.DataFrame(geo.drop(columns="geometry"))
except Exception as error:
    st.error(f"Data loading failed for {region_label}: {error}")
    st.stop()


# ============================================================
# 7. FILTERS
# ============================================================

st.sidebar.markdown("### Analysis filters")

valid_priority = pd.to_numeric(
    df["priority_score"], errors="coerce"
).dropna()

valid_lst = pd.to_numeric(
    df["mean_lst_c"], errors="coerce"
).dropna()

if valid_priority.empty:
    st.error("No valid priority scores are available.")
    st.stop()

p_min = float(valid_priority.min())
p_max = float(valid_priority.max())

if p_min == p_max:
    p_min = max(0.0, p_min - 0.5)
    p_max = min(100.0, p_max + 0.5)

if p_min >= p_max:
    p_min, p_max = 0.0, 100.0

p_default_min = max(0.0, min(100.0, float(valid_priority.min())))
p_default_max = max(0.0, min(100.0, float(valid_priority.max())))

if p_default_min >= p_default_max:
    p_default_min = p_min
    p_default_max = p_max

priority_range = st.sidebar.slider(
    "Priority score range",
    min_value=float(p_min),
    max_value=float(p_max),
    value=(float(p_default_min), float(p_default_max)),
    step=max(0.1, round((p_max - p_min) / 100, 2))
)

if not valid_lst.empty:

    lst_min_value = float(valid_lst.min())
    lst_max_value = float(valid_lst.max())

    if lst_min_value == lst_max_value:
        lst_min_value -= 0.1
        lst_max_value += 0.1

    lst_range = st.sidebar.slider(
        "Land surface temperature (°C)",
        min_value=lst_min_value,
        max_value=lst_max_value,
        value=(lst_min_value, lst_max_value),
        step=0.1
    )

else:
    lst_range = (0.0, 100.0)
    st.sidebar.caption("Thermal filter unavailable: no valid LST values.")

quality_options = sorted(
    df["data_quality"].dropna().unique().tolist()
)

allowed_quality = st.sidebar.multiselect(
    "Data quality",
    options=quality_options,
    default=quality_options
)

financial_available = any(
    column in df.columns
    for column in [
        "expected_annual_energy_saving_kwh",
        "expected_annual_gross_savings_inr",
        "expected_annual_net_savings_inr",
    ]
)

if financial_available:

    scenario_label = st.sidebar.select_slider(
        "Simulation scenario",
        options=list(SCENARIOS.keys()),
        value="Expected"
    )

else:
    scenario_label = "Expected"

scenario = SCENARIOS[scenario_label]

st.sidebar.divider()
st.sidebar.caption("Satellite observation period: 2025")
st.sidebar.caption("HelioShield | Research prototype")


# ============================================================
# 8. FILTERED DATA
# ============================================================

filtered_mask = (
    df["priority_score"].between(
        priority_range[0], priority_range[1]
    )
    & df["data_quality"].isin(allowed_quality)
)

if not valid_lst.empty:
    filtered_mask &= df["mean_lst_c"].between(
        lst_range[0], lst_range[1]
    )

filtered = df.loc[filtered_mask].copy()


# ============================================================
# 9. HEADER
# ============================================================

st.markdown(
    f"""
    <div class="page-header">
        <div class="eyebrow">Bengaluru | Urban Climate Analytics</div>
        <h1>Urban Heat Mitigation Dashboard</h1>
        <p>
            {region_label} | Building-level spatial intelligence
            for prioritising cool-roof interventions.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    This platform combines satellite-derived thermal and
    vegetation indicators with building footprints and
    intervention scenarios to support urban heat mitigation planning.
    """
)


# ============================================================
# 10. OVERVIEW
# ============================================================

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("## Study area overview")

st.markdown(
    '<div class="section-description">'
    'Summary of buildings matching your selected filters.'
    '</div>',
    unsafe_allow_html=True
)

total_buildings = len(filtered)

high_priority = filtered[
    filtered["priority_category"].isin(["High", "Very High"])
].shape[0]

mean_lst = filtered["mean_lst_c"].mean()
mean_priority = filtered["priority_score"].mean()

m1, m2, m3 = st.columns(3)

m1.metric("Buildings analysed", f"{total_buildings:,}")
m2.metric("High-priority buildings", f"{high_priority:,}")
m3.metric(
    "Mean satellite LST",
    f"{mean_lst:.2f} °C" if pd.notna(mean_lst) else "N/A"
)

m4, m5, m6 = st.columns(3)

m4.metric(
    "Mean priority score",
    f"{mean_priority:.1f}/100"
    if pd.notna(mean_priority) else "N/A"
)

energy_column = f"{scenario}_annual_energy_saving_kwh"
carbon_column = f"{scenario}_avoided_co2_tonnes_per_year"

annual_energy = (
    pd.to_numeric(filtered[energy_column], errors="coerce").sum()
    if energy_column in filtered.columns else None
)

annual_carbon = (
    pd.to_numeric(filtered[carbon_column], errors="coerce").sum()
    if carbon_column in filtered.columns else None
)

m5.metric(
    "Estimated annual energy saving",
    f"{annual_energy:,.0f} kWh"
    if annual_energy is not None else "N/A"
)

m6.metric(
    "Estimated annual CO₂ avoidance",
    f"{annual_carbon:,.1f} tonnes"
    if annual_carbon is not None else "N/A"
)

st.caption(
    f"Scenario: {scenario_label}. Energy and carbon figures "
    "are model estimates, not measured outcomes."
)


# ============================================================
# 11. SPATIAL PRIORITY MAP
# ============================================================

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("## Spatial priority assessment")

st.markdown(
    '<div class="section-description">'
    'Explore the spatial distribution of building-level priorities.'
    '</div>',
    unsafe_allow_html=True
)

geojson_data, bounds, map_count = prepare_map_data(
    region,
    float(priority_range[0]),
    float(priority_range[1]),
    float(lst_range[0]),
    float(lst_range[1]),
    tuple(allowed_quality)
)

if not geojson_data:
    st.warning(
        "No buildings match the current filters. "
        "Adjust the filters to view the map."
    )
else:

    longitude = (bounds[0] + bounds[2]) / 2
    latitude = (bounds[1] + bounds[3]) / 2

    layer = pdk.Layer(
        "GeoJsonLayer",
        data=geojson_data,
        get_fill_color="properties.fill_color",
        get_line_color=[65, 82, 92, 150],
        get_line_width=0.5,
        line_width_min_pixels=0.4,
        pickable=True,
        stroked=True,
        filled=True,
        auto_highlight=True
    )

    view_state = pdk.ViewState(
        latitude=latitude,
        longitude=longitude,
        zoom=11,
        pitch=0
    )

    tooltip = {
        "html": """
        <div style="padding:6px;">
        <b>Building:</b> {building_id}<br/>
        <b>Priority:</b> {priority_category}<br/>
        <b>Score:</b> {priority_score}<br/>
        <b>Data quality:</b> {data_quality}<br/>
        <b>Mean LST:</b> {mean_lst_c} °C<br/>
        <b>NDVI:</b> {mean_ndvi}<br/>
        <b>NDBI:</b> {mean_ndbi}
        </div>
        """,
        "style": {
            "backgroundColor": "#183447",
            "color": "#ffffff",
            "fontSize": "12px"
        }
    }

    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style=(
            "https://basemaps.cartocdn.com/gl/"
            "positron-gl-style/style.json"
        )
    )

    st.pydeck_chart(deck, use_container_width=True, height=570)

    st.caption(
        f"Displaying {map_count:,} building footprints "
        f"for {region_label}."
    )

legend_cols = st.columns(4)

for col, (label, color) in zip(
    legend_cols,
    [
        ("Very High", "#be4141"),
        ("High", "#da8941"),
        ("Moderate", "#dab85b"),
        ("Low", "#5e9777"),
    ]
):
    col.markdown(
        f"""
        <div class="legend-item">
            <span class="legend-dot" style="background:{color};"></span>
            {label}
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 12. PRIORITY DISTRIBUTION
# ============================================================

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("## Priority distribution")

if not filtered.empty:

    priority_order = ["Very High", "High", "Moderate", "Low", "Not Assessed"]

    priority_counts = (
        filtered["priority_category"]
        .value_counts()
        .reindex(priority_order, fill_value=0)
        .rename_axis("Priority")
        .reset_index(name="Buildings")
    )

    fig_priority = px.bar(
        priority_counts,
        x="Priority",
        y="Buildings",
        color="Priority",
        color_discrete_map=PLOT_COLORS,
        text="Buildings"
    )

    fig_priority.update_layout(
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="DM Sans", color="#435565"),
        margin=dict(l=15, r=15, t=20, b=15),
        xaxis_title=None,
        yaxis_title="Number of buildings"
    )

    st.plotly_chart(fig_priority, use_container_width=True)

else:
    st.info("No records available for the selected filters.")


# ============================================================
# 13. SCENARIO COMPARISON
# ============================================================

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("## Intervention scenario comparison")

scenario_columns = {
    "Energy saving (kWh/year)": "annual_energy_saving_kwh",
    "Gross savings (INR/year)": "annual_gross_savings_inr",
    "Net savings (INR/year)": "annual_net_savings_inr",
    "CO₂ avoidance (tonnes/year)": "avoided_co2_tonnes_per_year",
}

available_scenario_columns = [
    f"{prefix}_{suffix}"
    for prefix in SCENARIOS.values()
    for suffix in scenario_columns.values()
    if f"{prefix}_{suffix}" in df.columns
]

if available_scenario_columns:

    scenario_rows = []

    for label, prefix in SCENARIOS.items():

        row = {"Scenario": label}

        for display_name, suffix in scenario_columns.items():

            column = f"{prefix}_{suffix}"

            row[display_name] = (
                pd.to_numeric(filtered[column], errors="coerce").sum()
                if column in filtered.columns else np.nan
            )

        scenario_rows.append(row)

    scenario_summary = pd.DataFrame(scenario_rows)

    c1, c2 = st.columns(2)

    with c1:

        if scenario_summary["Energy saving (kWh/year)"].notna().any():

            fig_energy = px.bar(
                scenario_summary,
                x="Scenario",
                y="Energy saving (kWh/year)",
                color="Scenario",
                color_discrete_sequence=[
                    "#8da8b5", "#287c78", "#183447"
                ],
                text_auto=".3s"
            )

            fig_energy.update_layout(
                title="Estimated annual electricity savings",
                showlegend=False,
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(family="DM Sans", color="#435565")
            )

            st.plotly_chart(fig_energy, use_container_width=True)

    with c2:

        if scenario_summary["CO₂ avoidance (tonnes/year)"].notna().any():

            fig_carbon = px.bar(
                scenario_summary,
                x="Scenario",
                y="CO₂ avoidance (tonnes/year)",
                color="Scenario",
                color_discrete_sequence=[
                    "#8da8b5", "#287c78", "#183447"
                ],
                text_auto=".3s"
            )

            fig_carbon.update_layout(
                title="Estimated annual CO₂ avoidance",
                showlegend=False,
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(family="DM Sans", color="#435565")
            )

            st.plotly_chart(fig_carbon, use_container_width=True)

    st.markdown("### Scenario summary")

    st.dataframe(
        scenario_summary,
        hide_index=True,
        use_container_width=True
    )

else:
    st.info(
        "Scenario comparison is unavailable because the regional "
        "financial and carbon datasets do not contain scenario columns."
    )


# ============================================================
# 14. FINANCIAL ASSESSMENT
# ============================================================

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("## Financial assessment")

required_financial = [
    "estimated_installation_cost_inr",
    "estimated_annual_maintenance_inr",
    f"{scenario}_annual_gross_savings_inr",
    f"{scenario}_annual_net_savings_inr",
]

if all(column in filtered.columns for column in required_financial):

    installation_cost = pd.to_numeric(
        filtered["estimated_installation_cost_inr"],
        errors="coerce"
    ).sum()

    annual_maintenance = pd.to_numeric(
        filtered["estimated_annual_maintenance_inr"],
        errors="coerce"
    ).sum()

    gross_savings = pd.to_numeric(
        filtered[f"{scenario}_annual_gross_savings_inr"],
        errors="coerce"
    ).sum()

    net_savings = pd.to_numeric(
        filtered[f"{scenario}_annual_net_savings_inr"],
        errors="coerce"
    ).sum()

    payback_column = f"{scenario}_simple_payback_years"

    valid_payback = pd.Series(dtype=float)

    if payback_column in filtered.columns:
        valid_payback = pd.to_numeric(
            filtered[payback_column],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

    mean_payback = (
        valid_payback.mean()
        if not valid_payback.empty else None
    )

    f1, f2, f3 = st.columns(3)

    f1.metric(
        "Estimated installation cost",
        f"₹{installation_cost / 1e7:.2f} crore"
    )

    f2.metric(
        "Annual gross savings",
        f"₹{gross_savings / 1e5:.2f} lakh"
    )

    f3.metric(
        "Annual net savings",
        f"₹{net_savings / 1e5:.2f} lakh"
    )

    f4, f5 = st.columns(2)

    f4.metric(
        "Annual maintenance estimate",
        f"₹{annual_maintenance / 1e5:.2f} lakh"
    )

    f5.metric(
        "Mean simple payback period",
        f"{mean_payback:.2f} years"
        if mean_payback is not None else "N/A"
    )

    st.caption(
        "Financial estimates use illustrative assumptions and are "
        "not verified market quotations or guaranteed returns."
    )

else:
    st.info(
        f"Complete financial analysis data is not available for {region_label}."
    )


# ============================================================
# 15. BUILDING EXPLORER
# ============================================================

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("## Building-level assessment")

search_id = st.text_input(
    "Find a building by ID",
    placeholder="Enter a building ID, e.g. B0399"
)

table_data = filtered.copy()

if search_id.strip():
    table_data = table_data[
        table_data["building_id"].astype(str).str.contains(
            search_id.strip(),
            case=False,
            na=False,
            regex=False
        )
    ]

display_columns = [
    "building_id",
    "building_area_m2",
    "mean_lst_c",
    "mean_ndvi",
    "mean_ndbi",
    "priority_score",
    "priority_category",
    "data_quality",
]

for column in [
    f"{scenario}_annual_energy_saving_kwh",
    f"{scenario}_annual_net_savings_inr",
    f"{scenario}_avoided_co2_tonnes_per_year",
]:
    if column in table_data.columns:
        display_columns.append(column)

available_display = [
    column for column in display_columns
    if column in table_data.columns
]

table_data = table_data[available_display].rename(
    columns={
        "building_id": "Building ID",
        "building_area_m2": "Footprint area (m²)",
        "mean_lst_c": "Mean LST (°C)",
        "mean_ndvi": "NDVI",
        "mean_ndbi": "NDBI",
        "priority_score": "Priority score",
        "priority_category": "Priority category",
        "data_quality": "Data quality",
        f"{scenario}_annual_energy_saving_kwh": "Annual energy saving (kWh)",
        f"{scenario}_annual_net_savings_inr": "Annual net savings (INR)",
        f"{scenario}_avoided_co2_tonnes_per_year": "CO₂ avoidance (tonnes/year)",
    }
)

st.dataframe(
    table_data,
    hide_index=True,
    use_container_width=True,
    height=420
)

st.caption(f"{len(table_data):,} building records displayed.")


# ============================================================
# 16. DATA QUALITY
# ============================================================

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("## Data quality assessment")

if not filtered.empty:

    quality_counts = (
        filtered["data_quality"]
        .value_counts()
        .rename_axis("Quality")
        .reset_index(name="Buildings")
    )

    fig_quality = px.pie(
        quality_counts,
        names="Quality",
        values="Buildings",
        hole=0.58,
        color="Quality",
        color_discrete_map=QUALITY_COLORS
    )

    fig_quality.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="DM Sans", color="#435565"),
        margin=dict(l=15, r=15, t=20, b=15),
        legend_title_text="Data quality"
    )

    st.plotly_chart(fig_quality, use_container_width=True)

else:
    st.info("No quality records available.")


# ============================================================
# 17. METHODOLOGY
# ============================================================

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

with st.expander("Methodology, assumptions and limitations"):

    st.markdown(
        """
        ### Data sources

        - Landsat 8 and Landsat 9 Collection 2 Level-2:
          land surface temperature.
        - Sentinel-2 Surface Reflectance:
          NDVI and NDBI.
        - OpenStreetMap: mapped building footprints.
        - CEA CO₂ Baseline Database: emissions factor used
          for carbon estimates.

        ### Priority methodology

        | Indicator | Weight |
        |---|---:|
        | Thermal indicator | 50% |
        | Vegetation indicator | 30% |
        | Built-up indicator | 20% |

        Priority scores are normalised within each region.
        They are relative planning indicators, not direct
        measurements of health risk.

        ### Thermal simulation

        The cool-roof model uses simplified heat-transfer
        assumptions to estimate potential changes in roof
        heat transfer and cooling electricity.

        ### Financial assumptions

        Financial estimates use illustrative assumptions for
        installation cost, electricity tariff and maintenance.

        ### Scientific limitations

        1. Land surface temperature is not air or indoor temperature.
        2. Landsat thermal native resolution is coarser than the
           30 m output grid.
        3. Building indicators are buffer-based estimates.
        4. NDVI and NDBI are indicators, not perfect classifiers.
        5. Actual cool-roof performance depends on roof material,
           insulation, weather, occupancy and cooling use.
        6. Energy and carbon outcomes are scenario estimates.
        7. OpenStreetMap footprints may be incomplete or outdated.
        8. Scores should not be used as absolute comparisons
           between different regions.
        """
    )


# ============================================================
# 18. FOUR-REGION TECHNICAL AUDIT
# ============================================================

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("## Technical assessment and audit report")

st.markdown(
    '<div class="section-description">'
    'Four-region technical assessment using processed building '
    'indicators, priority outputs and aligned satellite imagery.'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Project-level technical assessment for research and hackathon "
    "evaluation. This is not an independent statutory audit or "
    "third-party certification."
)


# ------------------------------------------------------------
# 18.1 AUDIT FILE DISCOVERY
# ------------------------------------------------------------

def get_audit_files(region):

    if region == "peenya":
        base = BASE_DIR / "data/processed"
    else:
        base = BASE_DIR / "data/processed" / region

    return {
        "indicators": base / f"{region}_building_indicators.csv",
        "priorities": base / f"{region}_building_priorities.csv",
        "quality": base / f"{region}_building_quality.csv",
        "financial": base / f"{region}_financial_analysis.csv",
        "carbon": base / f"{region}_carbon_analysis.csv",
    }


def find_audit_raster(region, raster_type):

    directories = [
        BASE_DIR / "data/processed" / region,
        BASE_DIR / "data/processed",
        BASE_DIR / "data/raw" / region,
        BASE_DIR / "data/raw",
    ]

    if raster_type == "sentinel":

        exact_names = [
            f"{region}_sentinel_aligned_30m.tif",
            f"{region}_sentinel_aligned.tif",
            f"{region}_satellite_indices_2025.tif",
            f"{region}_sentinel.tif",
        ]

        patterns = [
            "*sentinel*aligned*.tif",
            "*satellite*indices*.tif",
            "*sentinel*.tif",
        ]

    else:

        exact_names = [
            f"{region}_landsat_aligned_30m.tif",
            f"{region}_landsat_aligned.tif",
            f"{region}_landsat_lst_2025.tif",
            f"{region}_landsat.tif",
        ]

        patterns = [
            "*landsat*aligned*.tif",
            "*landsat*lst*.tif",
            "*landsat*.tif",
        ]

    for directory in directories:

        for filename in exact_names:

            candidate = directory / filename

            if candidate.exists():
                return candidate

    for directory in directories:

        if not directory.exists():
            continue

        for pattern in patterns:

            matches = sorted(directory.glob(pattern))

            if matches:
                return matches[0]

    return None


# ------------------------------------------------------------
# 18.2 AUDIT CSV LOADING
# ------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=20)
def load_audit_csv(path):

    path = Path(path)

    if not path.exists():
        return None

    return pd.read_csv(path)


def load_audit_data(region):

    files = get_audit_files(region)

    return {
        key: load_audit_csv(str(path))
        for key, path in files.items()
    }


# ------------------------------------------------------------
# 18.3 RASTER READING
# ------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=20)
def read_audit_raster(path):

    with rasterio.open(path) as src:

        bands = src.read(masked=True).astype("float32")

        metadata = {
            "count": src.count,
            "width": src.width,
            "height": src.height,
            "crs": str(src.crs),
            "resolution": src.res,
            "descriptions": list(src.descriptions),
            "nodata": src.nodata,
        }

        bounds = (
            src.bounds.left,
            src.bounds.right,
            src.bounds.bottom,
            src.bounds.top
        )

    return bands, bounds, metadata


def identify_sentinel_bands(metadata):

    descriptions = metadata.get("descriptions", [])

    ndvi_band = None
    ndbi_band = None

    for index, description in enumerate(descriptions):

        if not description:
            continue

        name = str(description).lower()

        if "ndvi" in name:
            ndvi_band = index

        elif "ndbi" in name:
            ndbi_band = index

    # Fallback only when descriptions are unavailable.
    if ndvi_band is None and ndbi_band is None:
        if metadata["count"] >= 2:
            ndvi_band, ndbi_band = 0, 1
        elif metadata["count"] == 1:
            ndvi_band = 0

    return ndvi_band, ndbi_band


# ------------------------------------------------------------
# 18.4 RASTER DISPLAY
# ------------------------------------------------------------

def display_audit_raster(
    raster_path,
    band_index,
    title,
    cmap,
    unit,
    vmin=None,
    vmax=None,
    description=None
):

    if raster_path is None:
        st.warning(f"{title}: raster file was not found.")
        return

    try:

        bands, bounds, metadata = read_audit_raster(
            str(raster_path)
        )

        if band_index is None or band_index >= metadata["count"]:
            st.warning(f"{title}: required raster band is unavailable.")
            return

        data = bands[band_index]
        valid = data.compressed()

        if len(valid) == 0:
            st.warning(f"{title}: no valid raster pixels.")
            return

        low = (
            vmin if vmin is not None
            else float(np.nanpercentile(valid, 2))
        )

        high = (
            vmax if vmax is not None
            else float(np.nanpercentile(valid, 98))
        )

        if low == high:
            high = low + 0.01

        fig, ax = plt.subplots(figsize=(7, 5))

        image = ax.imshow(
            data,
            cmap=cmap,
            vmin=low,
            vmax=high,
            extent=bounds,
            origin="upper"
        )

        ax.set_title(
            title,
            fontsize=12,
            fontweight="bold",
            color="#183447",
            pad=12
        )

        ax.set_xlabel("Raster X coordinate")
        ax.set_ylabel("Raster Y coordinate")

        colorbar = fig.colorbar(image, ax=ax, shrink=0.82)
        colorbar.set_label(unit)

        ax.tick_params(labelsize=8, colors="#435565")

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True, clear_figure=True)
        plt.close(fig)

        st.caption(
            f"File: {raster_path.name} | Band: {band_index + 1} | "
            f"CRS: {metadata['crs']} | "
            f"Valid pixels: {len(valid):,} | "
            f"Mean: {np.mean(valid):.4f}"
        )

        if description:
            st.caption(description)

    except Exception as error:
        st.warning(f"Unable to display {title}: {error}")


# ------------------------------------------------------------
# 18.5 REGIONAL AUDIT CALCULATIONS
# ------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=12)
def calculate_regional_audit(region):

    datasets = load_audit_data(region)

    indicators = datasets["indicators"]
    priorities = datasets["priorities"]
    quality = datasets["quality"]

    if indicators is None or priorities is None:
        return None

    if "building_id" not in indicators.columns:
        return None

    if "building_id" not in priorities.columns:
        return None

    result = {}

    result["building_count"] = len(indicators)
    result["priority_count"] = len(priorities)

    indicator_ids = indicators["building_id"].dropna().astype(str)
    priority_ids = priorities["building_id"].dropna().astype(str)

    indicator_set = set(indicator_ids)
    priority_set = set(priority_ids)

    result["unique_indicator_ids"] = len(indicator_set)
    result["unique_priority_ids"] = len(priority_set)

    result["duplicate_indicator_ids"] = (
        len(indicator_ids) - len(indicator_set)
    )

    result["duplicate_priority_ids"] = (
        len(priority_ids) - len(priority_set)
    )

    result["matched_ids"] = len(
        indicator_set.intersection(priority_set)
    )

    result["unmatched_indicator_ids"] = len(
        indicator_set - priority_set
    )

    result["unmatched_priority_ids"] = len(
        priority_set - indicator_set
    )

    # Indicator statistics.
    for column in [
        "mean_lst_c",
        "mean_ndvi",
        "mean_ndbi",
        "mean_observation_count",
    ]:

        if column in indicators.columns:

            values = pd.to_numeric(
                indicators[column],
                errors="coerce"
            )

            valid = values.dropna()

            result[f"{column}_missing"] = int(values.isna().sum())

            result[f"{column}_mean"] = (
                float(valid.mean())
                if not valid.empty else None
            )

        else:

            result[f"{column}_missing"] = None
            result[f"{column}_mean"] = None

    # Priority distribution.
    if "priority_category" in priorities.columns:

        result["priority_distribution"] = (
            priorities["priority_category"]
            .fillna("Not Assessed")
            .astype(str)
            .str.strip()
            .str.title()
            .value_counts()
            .to_dict()
        )

    else:
        result["priority_distribution"] = {}

    # Quality distribution.
    quality_column = None

    if "data_quality" in priorities.columns:
        quality_column = "data_quality"
        quality_source = priorities

    elif "quality_class" in priorities.columns:
        quality_column = "quality_class"
        quality_source = priorities

    elif quality is not None and "data_quality" in quality.columns:
        quality_column = "data_quality"
        quality_source = quality

    elif quality is not None and "quality_class" in quality.columns:
        quality_column = "quality_class"
        quality_source = quality

    else:
        quality_source = None

    if quality_column and quality_source is not None:

        result["quality_distribution"] = (
            normalize_quality(quality_source[quality_column])
            .value_counts()
            .to_dict()
        )

    else:
        result["quality_distribution"] = {}

    # Priority score statistics.
    if "priority_score" in priorities.columns:

        scores = pd.to_numeric(
            priorities["priority_score"],
            errors="coerce"
        ).dropna()

        result["mean_priority"] = (
            float(scores.mean()) if not scores.empty else None
        )

        result["min_priority"] = (
            float(scores.min()) if not scores.empty else None
        )

        result["max_priority"] = (
            float(scores.max()) if not scores.empty else None
        )

    else:

        result["mean_priority"] = None
        result["min_priority"] = None
        result["max_priority"] = None

    return result


# ------------------------------------------------------------
# 18.6 AUDIT METHODOLOGY
# ------------------------------------------------------------

with st.expander("Audit scope, methodology and assessment criteria"):

    st.markdown(
        """
        ### Satellite data sources

        **Landsat 8 and Landsat 9 Collection 2 Level 2**

        - Observation period: 2025
        - Thermal band: ST_B10
        - Quality screening: QA_PIXEL and QA_RADSAT
        - LST conversion:

        `LST (°C) = ST_B10 × 0.00341802 + 149 − 273.15`

        **Sentinel-2 Surface Reflectance Harmonized**

        - NDVI = (B8 − B4) / (B8 + B4)
        - NDBI = (B11 − B8) / (B11 + B8)
        - Retained SCL classes: 4, 5, 6 and 7

        ### Spatial processing

        - Projected CRS: EPSG:32643
        - Common aligned grid: 30 metres
        - Landsat building buffer: 100 metres
        - Sentinel building buffer: 30 metres

        Resampling Landsat to a 30-metre grid does not create
        native 30-metre thermal detail.

        ### Priority methodology

        | Indicator | Weight |
        |---|---:|
        | Thermal | 50% |
        | Vegetation deficit | 30% |
        | Built-up intensity | 20% |

        | Priority category | Score |
        |---|---:|
        | Very High | ≥ 70 |
        | High | ≥ 50 and < 70 |
        | Moderate | ≥ 30 and < 50 |
        | Low | < 30 |

        Scores are normalised within each region and are not
        absolute comparisons between regions.

        ### Validation boundary

        These checks assess internal data consistency.
        They do not constitute independent scientific validation,
        field verification or third-party certification.
        """
    )


# ------------------------------------------------------------
# 18.7 LOAD FOUR REGIONAL AUDITS
# ------------------------------------------------------------

regional_results = {}

for label, region_key in REGIONAL_AUDIT_ORDER:

    try:
        audit = calculate_regional_audit(region_key)

        if audit is not None:
            regional_results[label] = audit

    except Exception as error:
        st.warning(f"Audit calculation failed for {label}: {error}")


# ------------------------------------------------------------
# 18.8 CONSOLIDATED COMPARISON
# ------------------------------------------------------------

st.markdown("### Consolidated regional assessment")

comparison_rows = []

for label, region_key in REGIONAL_AUDIT_ORDER:

    audit = regional_results.get(label)

    if audit is None:
        continue

    comparison_rows.append({
        "Region": label,
        "Buildings": audit["building_count"],
        "Priority records": audit["priority_count"],
        "Matched IDs": audit["matched_ids"],
        "Mean LST (°C)": audit["mean_lst_c_mean"],
        "Mean NDVI": audit["mean_ndvi_mean"],
        "Mean NDBI": audit["mean_ndbi_mean"],
        "Mean priority": audit["mean_priority"],
    })

if comparison_rows:

    comparison_df = pd.DataFrame(comparison_rows)

    st.dataframe(
        comparison_df,
        hide_index=True,
        use_container_width=True
    )

else:
    st.warning(
        "Regional audit CSV files could not be found. "
        "Check your processed-data directory."
    )


# ------------------------------------------------------------
# 18.9 INDIVIDUAL REGIONAL AUDIT DETAILS
# ------------------------------------------------------------

for label, region_key in REGIONAL_AUDIT_ORDER:

    audit = regional_results.get(label)

    with st.expander(
        f"{label} — Detailed Technical Audit",
        expanded=(label == region_label)
    ):

        if audit is None:
            st.warning(
                f"Required indicator or priority CSV is missing for {label}."
            )
            continue

        st.markdown(f"### {label} regional assessment")

        a1, a2, a3, a4 = st.columns(4)

        a1.metric("Mapped buildings", f"{audit['building_count']:,}")
        a2.metric("Priority records", f"{audit['priority_count']:,}")
        a3.metric("Matched IDs", f"{audit['matched_ids']:,}")

        a4.metric(
            "Mean priority score",
            format_number(audit["mean_priority"])
        )

        st.markdown("#### Satellite indicator statistics")

        i1, i2, i3 = st.columns(3)

        i1.metric(
            "Mean LST",
            (
                f"{audit['mean_lst_c_mean']:.2f} °C"
                if audit["mean_lst_c_mean"] is not None else "N/A"
            )
        )

        i2.metric(
            "Mean NDVI",
            format_number(audit["mean_ndvi_mean"], 4)
        )

        i3.metric(
            "Mean NDBI",
            format_number(audit["mean_ndbi_mean"], 4)
        )

        landsat_path = find_audit_raster(region_key, "landsat")
        sentinel_path = find_audit_raster(region_key, "sentinel")

        ndvi_band = None
        ndbi_band = None

        if sentinel_path is not None:

            try:
                _, _, sentinel_metadata = read_audit_raster(
                    str(sentinel_path)
                )

                ndvi_band, ndbi_band = identify_sentinel_bands(
                    sentinel_metadata
                )

            except Exception as error:
                st.warning(f"Sentinel metadata error: {error}")

        st.markdown("#### Satellite-derived spatial maps")

        col1, col2 = st.columns(2)

        with col1:
            display_audit_raster(
                landsat_path,
                0,
                f"{label} — Land Surface Temperature",
                "inferno",
                "Raster values",
                description=(
                    "Confirm the raster's stored units and scale before "
                    "interpreting values as degrees Celsius."
                )
            )

        with col2:
            display_audit_raster(
                sentinel_path,
                ndvi_band,
                f"{label} — NDVI",
                "RdYlGn",
                "NDVI",
                vmin=-1,
                vmax=1
            )

        col3, col4 = st.columns(2)

        with col3:
            display_audit_raster(
                sentinel_path,
                ndbi_band,
                f"{label} — NDBI",
                "BrBG",
                "NDBI",
                vmin=-1,
                vmax=1
            )

        with col4:

            if landsat_path is not None:

                try:
                    _, _, landsat_metadata = read_audit_raster(
                        str(landsat_path)
                    )

                    band_count = landsat_metadata["count"]

                except Exception:
                    band_count = 0

                if band_count >= 2:
                    display_audit_raster(
                        landsat_path,
                        1,
                        f"{label} — Observation coverage",
                        "viridis",
                        "Observation count"
                    )
                else:
                    st.caption(
                        "No second Landsat band for observation coverage."
                    )

            else:
                st.caption("Landsat coverage raster unavailable.")

        st.markdown("#### Priority classification")

        distribution = audit["priority_distribution"]

        if distribution:

            priority_df = pd.DataFrame(
                list(distribution.items()),
                columns=["Priority category", "Buildings"]
            )

            priority_order = [
                "Very High", "High", "Moderate", "Low", "Not Assessed"
            ]

            priority_df["Priority category"] = pd.Categorical(
                priority_df["Priority category"],
                categories=priority_order,
                ordered=True
            )

            priority_df = priority_df.sort_values("Priority category")

            fig = px.bar(
                priority_df,
                x="Priority category",
                y="Buildings",
                color="Priority category",
                color_discrete_map=PLOT_COLORS,
                text="Buildings"
            )

            fig.update_layout(
                showlegend=False,
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(family="DM Sans", color="#435565"),
                xaxis_title=None,
                yaxis_title="Number of buildings"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("Priority category data is unavailable.")

        st.markdown("#### Data quality classification")

        quality_distribution = audit["quality_distribution"]

        if quality_distribution:

            quality_df = pd.DataFrame(
                list(quality_distribution.items()),
                columns=["Data quality", "Buildings"]
            )

            fig_quality = px.pie(
                quality_df,
                names="Data quality",
                values="Buildings",
                hole=0.55,
                color="Data quality",
                color_discrete_map=QUALITY_COLORS
            )

            st.plotly_chart(fig_quality, use_container_width=True)

        else:
            st.info("Quality classification data is unavailable.")

        st.markdown("#### Indicator completeness")

        missing_rows = []

        for column, display_name in [
            ("mean_lst_c", "LST"),
            ("mean_ndvi", "NDVI"),
            ("mean_ndbi", "NDBI"),
            ("mean_observation_count", "Observation count"),
        ]:

            missing = audit.get(f"{column}_missing")

            missing_rows.append({
                "Indicator": display_name,
                "Missing records": (
                    missing if missing is not None else "Unavailable"
                ),
                "Total records": audit["building_count"],
            })

        st.dataframe(
            pd.DataFrame(missing_rows),
            hide_index=True,
            use_container_width=True
        )

        st.markdown("#### Internal identifier validation")

        validation_rows = [
            ("Indicator records", audit["building_count"]),
            ("Priority records", audit["priority_count"]),
            ("Matched IDs", audit["matched_ids"]),
            ("Unmatched indicator IDs", audit["unmatched_indicator_ids"]),
            ("Unmatched priority IDs", audit["unmatched_priority_ids"]),
            ("Duplicate indicator IDs", audit["duplicate_indicator_ids"]),
            ("Duplicate priority IDs", audit["duplicate_priority_ids"]),
        ]

        st.dataframe(
            pd.DataFrame(
                validation_rows,
                columns=["Validation", "Result"]
            ),
            hide_index=True,
            use_container_width=True
        )

        if (
            audit["unmatched_indicator_ids"] == 0
            and audit["unmatched_priority_ids"] == 0
            and audit["duplicate_indicator_ids"] == 0
            and audit["duplicate_priority_ids"] == 0
        ):
            st.success(
                "All available indicator and priority identifiers "
                "match, with no duplicate IDs detected."
            )
        else:
            st.warning(
                "Identifier mismatches or duplicate IDs require review."
            )

        st.markdown(
            """
            **Interpretation and limitations**

            - Satellite indicators represent spatially aggregated conditions.
            - Landsat thermal values are not direct rooftop measurements.
            - NDVI and NDBI are spectral indicators.
            - Priority scores are relative within this region.
            - Energy and carbon values are scenario estimates.
            """
        )

        st.markdown("#### Supporting dataset availability")

        files = get_audit_files(region_key)

        availability_rows = [
            {
                "Dataset": key.replace("_", " ").title(),
                "Status": "Available" if path.exists() else "Not available"
            }
            for key, path in files.items()
        ]

        availability_rows.extend([
            {
                "Dataset": "Aligned Sentinel raster",
                "Status": "Available" if sentinel_path else "Not available"
            },
            {
                "Dataset": "Aligned Landsat raster",
                "Status": "Available" if landsat_path else "Not available"
            },
        ])

        st.dataframe(
            pd.DataFrame(availability_rows),
            hide_index=True,
            use_container_width=True
        )


# ============================================================
# 19. REGIONAL PDF REPORT GENERATOR
# ============================================================

def generate_regional_audit_pdf(region_label, region_key, audit):

    buffer = BytesIO()

    PAGE_BG = colors.HexColor("#F4F1E9")
    NAVY = colors.HexColor("#203849")
    SLATE = colors.HexColor("#65747A")
    GOLD = colors.HexColor("#A58A5B")
    PALE = colors.HexColor("#EAE5D9")

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=58,
        bottomMargin=48
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Times-Bold",
        fontSize=25,
        leading=31,
        textColor=NAVY,
        alignment=0,
        spaceAfter=12
    )

    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading1"],
        fontName="Times-Bold",
        fontSize=16,
        leading=21,
        textColor=NAVY,
        spaceBefore=15,
        spaceAfter=9
    )

    subheading_style = ParagraphStyle(
        "ReportSubheading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        textColor=GOLD,
        spaceBefore=10,
        spaceAfter=6
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8.7,
        leading=13,
        textColor=SLATE,
        spaceAfter=7
    )

    small_style = ParagraphStyle(
        "ReportSmall",
        parent=body_style,
        fontSize=7.5,
        leading=10
    )

    story = []

    def draw_page(canvas, document):

        canvas.saveState()

        width, height = A4

        canvas.setFillColor(PAGE_BG)
        canvas.rect(0, 0, width, height, fill=1, stroke=0)

        canvas.setStrokeColor(GOLD)
        canvas.setLineWidth(0.7)

        canvas.line(42, height - 38, width - 42, height - 38)

        canvas.setFont("Helvetica-Bold", 7)
        canvas.setFillColor(NAVY)

        canvas.drawString(
            42,
            height - 29,
            "HELIOSHIELD | TECHNICAL ASSESSMENT"
        )

        canvas.setStrokeColor(PALE)
        canvas.line(42, 35, width - 42, 35)

        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(SLATE)

        canvas.drawString(
            42,
            23,
            f"{region_label} | Bengaluru, Karnataka, India"
        )

        canvas.drawRightString(
            width - 42,
            23,
            f"Page {document.page}"
        )

        canvas.restoreState()

    def make_table(data, widths):

        table = Table(
            data,
            colWidths=widths,
            repeatRows=1
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
            ("TEXTCOLOR", (0, 1), (-1, -1), SLATE),
            ("GRID", (0, 0), (-1, -1), 0.4, PALE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))

        return table

    def fmt(value, decimals=2):
        return format_number(value, decimals)

    # Cover page.
    story.append(Spacer(1, 75))

    story.append(Paragraph(
        "HELIOSHIELD",
        ParagraphStyle(
            "Brand",
            parent=title_style,
            fontSize=13,
            leading=17,
            textColor=GOLD
        )
    ))

    story.append(Spacer(1, 18))

    story.append(Paragraph(
        "REGIONAL TECHNICAL<br/>ASSESSMENT REPORT",
        title_style
    ))

    story.append(HRFlowable(
        width="100%",
        thickness=1.4,
        color=GOLD,
        spaceBefore=8,
        spaceAfter=22
    ))

    story.append(Paragraph(
        region_label.upper(),
        ParagraphStyle(
            "RegionTitle",
            parent=title_style,
            fontSize=20,
            textColor=NAVY
        )
    ))

    story.append(Spacer(1, 16))

    story.append(Paragraph(
        "Urban Heat Assessment and Cool-Roof "
        "Intervention Prioritisation",
        ParagraphStyle(
            "Subtitle",
            parent=body_style,
            fontSize=12,
            leading=18,
            textColor=SLATE
        )
    ))

    story.append(Spacer(1, 55))

    cover_data = [
        ["DOCUMENT CONTROL", "DETAIL"],
        ["Report reference", f"HS-TA-{region_key.upper()}-2026"],
        ["Version", "1.0"],
        ["Assessment period", "2025 satellite observations"],
        ["Study location", f"{region_label}, Bengaluru, India"],
        ["Document type", "Regional technical assessment"],
        ["Prepared by", "HelioShield Project Team"],
    ]

    story.append(make_table(cover_data, [150, 300]))

    story.append(Spacer(1, 35))

    story.append(Paragraph(
        "This document presents a project-level technical "
        "assessment based on available satellite-derived indicators, "
        "mapped building footprints and processed regional datasets. "
        "Findings are subject to the methodological and data "
        "limitations described herein. Validation checks are "
        "internal consistency checks only; this report is not "
        "independent certification.",
        body_style
    ))

    story.append(PageBreak())

    # 01. Executive summary.
    story.append(Paragraph("01. EXECUTIVE SUMMARY", heading_style))

    story.append(Paragraph(
        f"This report presents the HelioShield technical assessment "
        f"for {region_label}. The assessment examines building-level "
        "thermal indicators, vegetation and built-up characteristics, "
        "intervention priority classification and available "
        "data-quality information.",
        body_style
    ))

    summary_rows = [
        ["Assessment metric", "Result"],
        ["Building indicator records", fmt(audit["building_count"])],
        ["Priority records", fmt(audit["priority_count"])],
        ["Matched building IDs", fmt(audit["matched_ids"])],
        [
            "Mean land surface temperature",
            (
                f"{fmt(audit['mean_lst_c_mean'])} °C"
                if audit["mean_lst_c_mean"] is not None else "Unavailable"
            )
        ],
        ["Mean NDVI", fmt(audit["mean_ndvi_mean"], 4)],
        ["Mean NDBI", fmt(audit["mean_ndbi_mean"], 4)],
        ["Mean priority score", fmt(audit["mean_priority"])],
    ]

    story.append(make_table(summary_rows, [260, 190]))

    # 02. Priority classification.
    story.append(Paragraph("02. PRIORITY CLASSIFICATION", heading_style))

    distribution = audit.get("priority_distribution", {})

    if distribution:

        priority_rows = [["Priority category", "Building count"]]

        for category in [
            "Very High", "High", "Moderate", "Low", "Not Assessed"
        ]:
            if category in distribution:
                priority_rows.append([category, fmt(distribution[category])])

        story.append(make_table(priority_rows, [260, 190]))

    else:
        story.append(Paragraph(
            "Priority classification data was unavailable.",
            body_style
        ))

    # 03. Quality.
    story.append(Paragraph("03. DATA QUALITY ASSESSMENT", heading_style))

    quality_distribution = audit.get("quality_distribution", {})

    if quality_distribution:

        quality_rows = [["Quality classification", "Building count"]]

        for category, count in sorted(quality_distribution.items()):
            quality_rows.append([str(category), fmt(count)])

        story.append(make_table(quality_rows, [260, 190]))

    else:
        story.append(Paragraph(
            "A separate quality classification was not available.",
            body_style
        ))

    # 04. Completeness.
    story.append(Paragraph("04. INDICATOR COMPLETENESS", heading_style))

    missing_rows = [
        ["Indicator", "Missing records", "Total records"]
    ]

    for column, label in [
        ("mean_lst_c", "Land surface temperature"),
        ("mean_ndvi", "NDVI"),
        ("mean_ndbi", "NDBI"),
        ("mean_observation_count", "Observation count"),
    ]:

        missing = audit.get(f"{column}_missing")

        missing_rows.append([
            label,
            fmt(missing) if missing is not None else "Unavailable",
            fmt(audit["building_count"])
        ])

    story.append(make_table(missing_rows, [220, 110, 110]))

    # 05. Identifier validation.
    story.append(Paragraph(
        "05. INTERNAL IDENTIFIER VALIDATION",
        heading_style
    ))

    validation_rows = [
        ["Validation check", "Result"],
        ["Unique indicator IDs", fmt(audit["unique_indicator_ids"])],
        ["Unique priority IDs", fmt(audit["unique_priority_ids"])],
        ["Matched IDs", fmt(audit["matched_ids"])],
        ["Unmatched indicator IDs", fmt(audit["unmatched_indicator_ids"])],
        ["Unmatched priority IDs", fmt(audit["unmatched_priority_ids"])],
        ["Duplicate indicator IDs", fmt(audit["duplicate_indicator_ids"])],
        ["Duplicate priority IDs", fmt(audit["duplicate_priority_ids"])],
    ]

    story.append(make_table(validation_rows, [260, 190]))

    # 06. Satellite maps.
    story.append(PageBreak())

    story.append(Paragraph(
        "06. SATELLITE-DERIVED SPATIAL INDICATORS",
        heading_style
    ))

    story.append(Paragraph(
        "Figures are generated from available aligned regional raster "
        "datasets. Interpretation is subject to source resolution, "
        "raster coverage, scale factors and resampling limitations.",
        body_style
    ))

    def make_raster_figure(
        path,
        band,
        title,
        cmap,
        unit,
        vmin=None,
        vmax=None
    ):

        if path is None:
            return None

        try:

            bands, bounds, metadata = read_audit_raster(str(path))

            if band is None or band >= metadata["count"]:
                return None

            data = bands[band]
            valid = data.compressed()

            if len(valid) == 0:
                return None

            low = (
                vmin if vmin is not None
                else float(np.nanpercentile(valid, 2))
            )

            high = (
                vmax if vmax is not None
                else float(np.nanpercentile(valid, 98))
            )

            if low == high:
                high = low + 0.01

            fig, ax = plt.subplots(figsize=(7.2, 4.8))

            fig.patch.set_facecolor("#F4F1E9")
            ax.set_facecolor("#F4F1E9")

            image = ax.imshow(
                data,
                cmap=cmap,
                vmin=low,
                vmax=high,
                extent=bounds,
                origin="upper"
            )

            ax.set_title(
                title,
                fontsize=12,
                color="#203849",
                fontweight="bold"
            )

            ax.set_xlabel("Raster X coordinate")
            ax.set_ylabel("Raster Y coordinate")

            colorbar = fig.colorbar(image, ax=ax, shrink=0.8)
            colorbar.set_label(unit)

            fig.tight_layout()

            image_buffer = BytesIO()

            fig.savefig(
                image_buffer,
                format="png",
                dpi=130,
                bbox_inches="tight",
                facecolor="#F4F1E9"
            )

            plt.close(fig)
            image_buffer.seek(0)

            return image_buffer

        except Exception:
            return None

    landsat_path = find_audit_raster(region_key, "landsat")
    sentinel_path = find_audit_raster(region_key, "sentinel")

    raster_figures = []

    if landsat_path:

        raster_figures.append((
            "Land surface temperature",
            make_raster_figure(
                landsat_path,
                0,
                f"{region_label} — Land Surface Temperature",
                "inferno",
                "Raster values"
            )
        ))

    if sentinel_path:

        try:

            _, _, metadata = read_audit_raster(str(sentinel_path))

            ndvi_band, ndbi_band = identify_sentinel_bands(metadata)

            raster_figures.append((
                "Vegetation index",
                make_raster_figure(
                    sentinel_path,
                    ndvi_band,
                    f"{region_label} — NDVI",
                    "RdYlGn",
                    "NDVI",
                    -1,
                    1
                )
            ))

            raster_figures.append((
                "Built-up index",
                make_raster_figure(
                    sentinel_path,
                    ndbi_band,
                    f"{region_label} — NDBI",
                    "BrBG",
                    "NDBI",
                    -1,
                    1
                )
            ))

        except Exception:
            pass

    for figure_title, figure_buffer in raster_figures:

        if figure_buffer is None:
            continue

        story.append(Paragraph(figure_title, subheading_style))

        # Correct ReportLab sizing: no invalid "proportional" kind.
        image = PDFImage(
            figure_buffer,
            width=440,
            height=285,
            kind="bound"
        )

        image.hAlign = "CENTER"

        story.append(image)
        story.append(Spacer(1, 12))

    if not any(item[1] is not None for item in raster_figures):

        story.append(Paragraph(
            "No aligned satellite raster figures were available "
            "for this region at the time of report generation.",
            body_style
        ))

    # 07. Methodology.
    story.append(PageBreak())

    story.append(Paragraph("07. TECHNICAL METHODOLOGY", heading_style))

    methodology = [
        (
            "Landsat data",
            "Landsat 8 and Landsat 9 Collection 2 Level-2 imagery "
            "was used to derive land surface temperature. The "
            "thermal conversion applied was LST (°C) = "
            "ST_B10 × 0.00341802 + 149 − 273.15, with quality "
            "screening using QA_PIXEL and QA_RADSAT."
        ),
        (
            "Sentinel-2 data",
            "Sentinel-2 Surface Reflectance Harmonized imagery "
            "was used to derive NDVI and NDBI. NDVI was calculated "
            "as (B8 − B4)/(B8 + B4), while NDBI was calculated "
            "as (B11 − B8)/(B11 + B8)."
        ),
        (
            "Spatial processing",
            "The analysis used a common projected grid in EPSG:32643 "
            "at a 30-metre output resolution. Landsat building buffers "
            "used a 100-metre radius and Sentinel building buffers "
            "used a 30-metre radius."
        ),
        (
            "Priority model",
            "The priority framework combines thermal conditions "
            "(50%), vegetation deficit (30%) and built-up intensity "
            "(20%). Scores are normalised within each study region."
        ),
        (
            "Building inventory",
            "Mapped building footprints are sourced from OpenStreetMap. "
            "These records may not represent every physical building "
            "in the study area."
        ),
    ]

    for heading, explanation in methodology:
        story.append(Paragraph(heading, subheading_style))
        story.append(Paragraph(explanation, body_style))

    # 08. Limitations.
    story.append(Paragraph(
        "08. INTERPRETATION AND LIMITATIONS",
        heading_style
    ))

    limitations = [
        "Landsat thermal data have an approximate native resolution "
        "of 100 metres. Resampling to a 30-metre grid does not create "
        "additional native thermal detail.",

        "Sentinel-2 NDVI and NDBI are derived from source imagery "
        "with different spatial resolution characteristics.",

        "Building-level buffer statistics represent surrounding "
        "neighbourhood conditions and are not direct rooftop "
        "temperature measurements.",

        "Overlapping buffers are not independent observations. "
        "Coverage percentages are constrained by the available raster extent.",

        "Priority scores are relative within each region and should "
        "not be interpreted as absolute comparisons between regions.",

        "Data-quality confidence and intervention priority are "
        "separate assessment dimensions.",

        "Thermal, energy, financial and carbon estimates are "
        "model-based outputs and are not measured outcomes.",

        "The carbon calculation uses a national grid-average factor "
        "of 0.675 kg CO₂/kWh and is not a Bengaluru-specific "
        "marginal emissions estimate.",

        "Internal identifier checks assess dataset consistency only. "
        "They do not constitute independent scientific validation, "
        "field verification or third-party certification.",
    ]

    for item in limitations:
        story.append(Paragraph("• " + item, body_style))

    # 09. Recommendations.
    story.append(Paragraph("09. RECOMMENDATIONS", heading_style))

    recommendations = [
        "Conduct field inspections of selected high-priority buildings.",
        "Validate satellite-derived indicators against ground observations.",
        "Obtain building-specific roof material and electricity consumption data.",
        "Review priority weights and thresholds using field evidence.",
        "Implement monitored cool-roof pilot projects.",
        "Maintain versioned input datasets, processing scripts and validation logs.",
    ]

    for item in recommendations:
        story.append(Paragraph("• " + item, body_style))

    story.append(Spacer(1, 20))

    story.append(HRFlowable(
        width="100%",
        thickness=0.8,
        color=GOLD,
        spaceBefore=8,
        spaceAfter=12
    ))

    story.append(Paragraph(
        "DOCUMENT END",
        ParagraphStyle(
            "DocumentEnd",
            parent=body_style,
            fontName="Helvetica-Bold",
            alignment=TA_CENTER,
            textColor=NAVY
        )
    ))

    story.append(Paragraph(
        "HelioShield | Regional Technical Assessment | Research prototype",
        ParagraphStyle(
            "DocumentFooter",
            parent=small_style,
            alignment=TA_CENTER
        )
    ))

    doc.build(
        story,
        onFirstPage=draw_page,
        onLaterPages=draw_page
    )

    buffer.seek(0)

    return buffer.getvalue()


# ============================================================
# 20. FOUR INDIVIDUAL PDF DOWNLOADS
# ============================================================

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

st.markdown("### Download regional technical reports")

st.markdown(
    "Generate a separate, region-specific technical assessment "
    "report for each study area. Reports include available satellite "
    "maps, indicator statistics, priority classifications, data "
    "quality results, internal validation, methodology and limitations."
)

download_columns = st.columns(2)

for index, (label, region_key) in enumerate(REGIONAL_AUDIT_ORDER):

    audit = regional_results.get(label)

    with download_columns[index % 2]:

        if audit is None:

            st.warning(
                f"{label}: Required audit datasets unavailable."
            )
            continue

        try:

            with st.spinner(f"Preparing {label} technical report..."):

                pdf_file = generate_regional_audit_pdf(
                    label,
                    region_key,
                    audit
                )

            st.download_button(
                label=f"Download {label} PDF Report",
                data=pdf_file,
                file_name=(
                    f"HelioShield_{region_key}_"
                    "Technical_Assessment_Report.pdf"
                ),
                mime="application/pdf",
                key=f"download_report_{region_key}",
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Could not generate the {label} report: {error}"
            )


# ============================================================
# 21. PROJECT-WIDE LIMITATIONS
# ============================================================

with st.expander(
    "Project-wide limitations, assumptions and recommendations"
):

    st.markdown(
        """
        ### Remote-sensing limitations

        1. Landsat thermal native resolution is approximately
           100 metres. Resampling to 30 metres does not create
           native 30-metre thermal detail.
        2. Sentinel-2 indices retain their source-resolution
           and resampling limitations.
        3. OpenStreetMap footprints may be incomplete or outdated.
        4. Building buffers can overlap.
        5. Coverage statistics depend on available raster extent.

        ### Thermal model limitations

        The model uses simplified heat-transfer assumptions.
        Actual performance depends on roof material, insulation,
        shading, weather, occupancy and HVAC operation.

        ### Financial limitations

        Installation costs, electricity tariffs, maintenance
        costs and payback estimates are illustrative assumptions.
        They are not verified quotations or guaranteed returns.

        ### Carbon limitations

        The model uses a national grid-average emissions factor
        of 0.675 kg CO₂/kWh. This is not a Bengaluru-specific
        marginal emissions factor.

        ### Priority interpretation

        Priority scores are normalised within individual regions.
        The same numerical score in two regions does not necessarily
        represent the same absolute thermal condition.

        ### Recommendations

        - Conduct site inspections of selected high-priority buildings.
        - Validate satellite indicators against ground observations.
        - Obtain building-specific electricity consumption data.
        - Review scoring weights and thresholds with field evidence.
        - Run monitored cool-roof pilot projects.
        - Maintain versioned input data, scripts and validation logs.
        """
    )


# ============================================================
# 22. FOOTER
# ============================================================

st.caption(
    "HelioShield Technical Assessment | "
    "Report reference: HS-TA-2026-001 | "
    "Version 1.2 | Project assessment, not independent certification."
)

st.markdown(
    f"""
    <div class="footer">
        <b style="color:#183447;">HELIOSHIELD</b><br/>
        Urban Heat Mitigation Decision Support Platform<br/>
        {region_label}, Bengaluru, India<br/>
        Research prototype | Satellite-derived indicators |
        Physics-based scenario estimates
    </div>
    """,
    unsafe_allow_html=True
)
