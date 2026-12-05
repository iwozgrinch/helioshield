
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Optional geospatial dependencies
try:
    import rasterio
    from rasterio.enums import Resampling
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False

try:
    import geopandas as gpd
    GEOPANDAS_AVAILABLE = True
except ImportError:
    GEOPANDAS_AVAILABLE = False


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HelioShield — Bengaluru Urban Heat Intelligence",
    page_icon="🌍",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent

st.title("🌍 HelioShield")
st.subheader("AI-Driven Urban Heat Intelligence & Cool-Roof Simulation")

st.caption(
    "Bengaluru urban heat analysis using OpenStreetMap building "
    "footprints, satellite-derived indicators where available, "
    "and prototype cool-roof simulation estimates."
)

st.divider()


# ============================================================
# 2. DATASET LOCATIONS
# ============================================================

CSV_FILE = PROJECT_DIR / "bengaluru_4areas_sim.csv"

DATA_DIRS = [
    PROJECT_DIR / "data",
    PROJECT_DIR / "data" / "processed",
    PROJECT_DIR / "data" / "satellite",
    PROJECT_DIR / "data" / "raw",
    PROJECT_DIR / "outputs",
    PROJECT_DIR / "outputs" / "rasters",
    PROJECT_DIR / "outputs" / "maps",
]

REGIONS = [
    "Peenya",
    "Whitefield",
    "Electronic City",
    "HSR Layout"
]


# ============================================================
# 3. DATASET DISCOVERY
# ============================================================

def discover_rasters(index_type):

    """
    Find existing satellite GeoTIFF files.
    Does not generate or fabricate satellite data.
    """

    keywords = {
        "NDVI": ["ndvi"],
        "NDBI": ["ndbi"],
        "LST": [
            "lst",
            "land_surface_temperature",
            "land-surface-temperature"
        ]
    }

    matches = []

    for directory in DATA_DIRS:

        if not directory.exists():
            continue

        for extension in ["*.tif", "*.tiff"]:

            for file in directory.rglob(extension):

                filename = file.stem.lower()

                if any(
                    keyword in filename
                    for keyword in keywords[index_type]
                ):
                    matches.append(file)

    return sorted(set(matches))


def discover_geojson():

    """
    Find existing OSM/building footprint GeoJSON files.
    """

    matches = []

    for directory in DATA_DIRS:

        if not directory.exists():
            continue

        for file in directory.rglob("*.geojson"):

            filename = file.stem.lower()

            if any(
                keyword in filename
                for keyword in ["building", "osm", "footprint"]
            ):
                matches.append(file)

    return sorted(set(matches))


# ============================================================
# 4. SATELLITE RASTER VISUALISATION
# ============================================================

def display_satellite_raster(file_path, index_type):

    """
    Display an existing satellite-derived GeoTIFF.
    Pixel values are read directly from the source raster.
    """

    if not RASTERIO_AVAILABLE:

        st.error(
            "Rasterio is not installed. "
            "Install it using: pip install rasterio"
        )
        return

    color_maps = {
        "NDVI": "RdYlGn",
        "NDBI": "YlOrBr",
        "LST": "inferno"
    }

    titles = {
        "NDVI": "Normalized Difference Vegetation Index",
        "NDBI": "Normalized Difference Built-up Index",
        "LST": "Land Surface Temperature"
    }

    try:

        with rasterio.open(file_path) as src:

            height = min(src.height, 1200)
            width = min(src.width, 1200)

            image = src.read(
                1,
                out_shape=(height, width),
                masked=True,
                resampling=Resampling.nearest
            )

            image = np.ma.masked_invalid(image)

            valid_values = image.compressed()

            if len(valid_values) == 0:

                st.warning("The selected raster contains no valid pixels.")
                return

            low, high = np.percentile(
                valid_values,
                [2, 98]
            )

            if low == high:
                low = float(np.min(valid_values))
                high = float(np.max(valid_values)) + 1e-9

            fig, ax = plt.subplots(figsize=(11, 7))

            raster_plot = ax.imshow(
                image,
                cmap=color_maps[index_type],
                vmin=low,
                vmax=high
            )

            ax.set_title(titles[index_type], fontsize=15)
            ax.set_xlabel("Raster columns")
            ax.set_ylabel("Raster rows")

            fig.colorbar(
                raster_plot,
                ax=ax,
                label="Stored raster pixel values"
            )

            st.pyplot(fig)
            plt.close(fig)

            # Actual raster metadata
            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Raster Width",
                f"{src.width:,} pixels"
            )

            col2.metric(
                "Raster Height",
                f"{src.height:,} pixels"
            )

            col3.metric(
                "Valid Pixels",
                f"{len(valid_values):,}"
            )

            st.markdown("**Raster metadata**")

            st.write({
                "File": file_path.name,
                "Coordinate Reference System": str(src.crs),
                "Resolution": str(src.res),
                "Bounds": str(src.bounds),
                "NoData Value": src.nodata,
                "Band Count": src.count
            })

            st.markdown("**Pixel statistics**")

            stat1, stat2, stat3 = st.columns(3)

            stat1.metric(
                "Minimum",
                f"{np.min(valid_values):.4f}"
            )

            stat2.metric(
                "Mean",
                f"{np.mean(valid_values):.4f}"
            )

            stat3.metric(
                "Maximum",
                f"{np.max(valid_values):.4f}"
            )

            st.caption(
                "Statistics represent stored raster values. "
                "Any scale factors, offsets or physical units must "
                "be verified against the original processing metadata."
            )

    except Exception as error:

        st.error(
            f"Unable to display raster {file_path.name}: {error}"
        )


# ============================================================
# 5. OSM BUILDING FOOTPRINT VISUALISATION
# ============================================================

def display_osm_map(file_path):

    """
    Display an existing OSM-derived building footprint GeoJSON.
    """

    if not GEOPANDAS_AVAILABLE:

        st.warning(
            "GeoPandas is not installed. "
            "Install it using: pip install geopandas"
        )
        return

    try:

        buildings = gpd.read_file(file_path)

        if buildings.empty:

            st.warning("The GeoJSON contains no building features.")
            return

        st.markdown("### OpenStreetMap Building Footprints")

        col1, col2 = st.columns(2)

        col1.metric(
            "Building Features",
            f"{len(buildings):,}"
        )

        col2.metric(
            "Coordinate System",
            str(buildings.crs)
        )

        # Display spatial distribution
        fig, ax = plt.subplots(figsize=(11, 8))

        buildings.plot(
            ax=ax,
            color="steelblue",
            edgecolor="black",
            linewidth=0.12,
            alpha=0.75
        )

        ax.set_title(
            "OSM Building Footprint Distribution",
            fontsize=15
        )

        ax.set_axis_off()

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            f"Source: {file_path.name}. "
            "This map displays the supplied building geometry."
        )

        with st.expander("View building attribute sample"):

            st.dataframe(
                buildings.drop(
                    columns="geometry",
                    errors="ignore"
                ).head(20),
                use_container_width=True
            )

    except Exception as error:

        st.error(
            f"Unable to display GeoJSON: {error}"
        )


# ============================================================
# 6. LOAD EXISTING MAIN DATASET
# ============================================================

if not CSV_FILE.exists():

    st.error(
        "Could not find bengaluru_4areas_sim.csv "
        "in the repository root."
    )

    st.stop()

df = pd.read_csv(CSV_FILE)

required_columns = [
    "location",
    "area_m2",
    "building_id"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"Main dataset is missing required columns: {missing_columns}"
    )

    st.stop()


# ============================================================
# 7. SIDEBAR — SIMULATION CONTROLS
# ============================================================

st.sidebar.title("🌍 HelioShield Controls")

st.sidebar.header("Study Area")

available_regions = sorted(
    df["location"].dropna().unique().tolist()
)

area_choice = st.sidebar.selectbox(
    "Select Bengaluru Region",
    ["All Areas"] + available_regions
)

st.sidebar.divider()

st.sidebar.header("Cool-Roof Simulation Assumptions")

albedo_new = st.sidebar.slider(
    "Proposed Cool-Roof Albedo",
    0.30, 0.90, 0.70, 0.05
)

albedo_old = st.sidebar.slider(
    "Assumed Baseline Albedo",
    0.05, 0.50, 0.20, 0.05
)

irradiance = st.sidebar.slider(
    "Solar Irradiance (W/m²)",
    300.0, 900.0, 550.0, 25.0
)

cooling_share = st.sidebar.slider(
    "Cooling Load Share",
    0.10, 0.80, 0.35, 0.05
)

cop = st.sidebar.slider(
    "Cooling System COP",
    1.5, 5.0, 3.0, 0.1
)

tariff = st.sidebar.slider(
    "Electricity Tariff (INR/kWh)",
    4.0, 14.0, 8.0, 0.5
)

hours_yr = st.sidebar.slider(
    "Cooling Hours / Year",
    500.0, 3000.0, 1500.0, 100.0
)


# ============================================================
# 8. FILTER DATA
# ============================================================

filtered = (
    df.copy()
    if area_choice == "All Areas"
    else df[df["location"] == area_choice].copy()
)

if filtered.empty:

    st.warning("No buildings found for this study area.")
    st.stop()


# ============================================================
# 9. EXISTING COOL-ROOF SIMULATION
# ============================================================

delta_albedo = max(
    0.0,
    albedo_new - albedo_old
)

filtered["sim_kwh_saved"] = (
    (
        irradiance
        * delta_albedo
        * filtered["area_m2"]
    ) / 1000.0
    * cooling_share
    / cop
    * hours_yr
)

filtered["sim_bill_savings_inr"] = (
    filtered["sim_kwh_saved"] * tariff
)


# ============================================================
# 10. DASHBOARD NAVIGATION
# ============================================================

overview_tab, satellite_tab, osm_tab, priority_tab = st.tabs([
    "🏠 Overview",
    "🛰️ Satellite Intelligence",
    "🏢 Building Footprints",
    "📊 Priority Analysis"
])


# ============================================================
# 11. OVERVIEW TAB
# ============================================================

with overview_tab:

    st.header("Bengaluru Cool-Roof Simulation Overview")

    st.caption(
        "Results below are prototype estimates based on the "
        "selected simulation assumptions."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Buildings Analysed",
        f"{len(filtered):,}"
    )

    col2.metric(
        "Total Footprint Area",
        f"{filtered['area_m2'].sum():,.0f} m²"
    )

    col3.metric(
        "Estimated Annual Savings",
        f"{filtered['sim_kwh_saved'].sum()/1000:,.2f} MWh"
    )

    col4.metric(
        "Estimated Financial Savings",
        f"₹{filtered['sim_bill_savings_inr'].sum():,.0f}"
    )

    st.divider()

    st.subheader("Regional Comparison")

    comparison_file = PROJECT_DIR / "bengaluru_comparison.png"

    if comparison_file.exists():

        st.image(
            str(comparison_file),
            caption="Estimated Annual Electricity Saved by Study Area (Prototype)",
            use_container_width=True
        )

    else:

        st.info("bengaluru_comparison.png is not available.")

    peenya_file = PROJECT_DIR / "peenya_overview.png"

    if peenya_file.exists():

        st.image(
            str(peenya_file),
            caption="Peenya Building Footprints and Area Distribution",
            use_container_width=True
        )

    else:

        st.info("peenya_overview.png is not available.")

    st.divider()

    st.subheader("Simulation Assumptions")

    st.write({
        "Proposed Albedo": albedo_new,
        "Baseline Albedo": albedo_old,
        "Solar Irradiance": irradiance,
        "Cooling Load Share": cooling_share,
        "Cooling System COP": cop,
        "Electricity Tariff": tariff,
        "Cooling Hours Per Year": hours_yr
    })


# ============================================================
# 12. SATELLITE INTELLIGENCE TAB
# ============================================================

with satellite_tab:

    st.header("Satellite-Based Urban Heat Intelligence")

    st.markdown(
        """
        Explore available satellite-derived indicators for Bengaluru.

        The following layers are displayed only when their corresponding
        processed raster datasets are present in the repository.
        """
    )

    st.info(
        "Satellite layers are separate from the cool-roof simulation. "
        "Their presence does not imply that the simulation directly "
        "uses their pixel values."
    )

    ndvi_tab, ndbi_tab, lst_tab = st.tabs([
        "🌱 NDVI",
        "🏙️ NDBI",
        "🌡️ Land Surface Temperature"
    ])

    # --------------------------------------------------------
    # NDVI
    # --------------------------------------------------------

    with ndvi_tab:

        st.subheader("Normalized Difference Vegetation Index")

        st.write(
            "NDVI is used to examine vegetation distribution "
            "and vegetation-related spatial patterns."
        )

        ndvi_files = discover_rasters("NDVI")

        if ndvi_files:

            selected_ndvi = st.selectbox(
                "Select NDVI Raster",
                ndvi_files,
                format_func=lambda x: x.name,
                key="ndvi_select"
            )

            display_satellite_raster(
                selected_ndvi,
                "NDVI"
            )

        else:

            st.warning(
                "No NDVI GeoTIFF found. Export the original "
                "NDVI output from your GEE processing workflow "
                "and place it in data/satellite/ or outputs/rasters/."
            )

    # --------------------------------------------------------
    # NDBI
    # --------------------------------------------------------

    with ndbi_tab:

        st.subheader("Normalized Difference Built-up Index")

        st.write(
            "NDBI helps examine built-up surface patterns "
            "using satellite-derived spectral information."
        )

        ndbi_files = discover_rasters("NDBI")

        if ndbi_files:

            selected_ndbi = st.selectbox(
                "Select NDBI Raster",
                ndbi_files,
                format_func=lambda x: x.name,
                key="ndbi_select"
            )

            display_satellite_raster(
                selected_ndbi,
                "NDBI"
            )

        else:

            st.warning(
                "No NDBI GeoTIFF found. Export the original "
                "NDBI output from your GEE processing workflow "
                "and place it in data/satellite/ or outputs/rasters/."
            )

    # --------------------------------------------------------
    # LST
    # --------------------------------------------------------

    with lst_tab:

        st.subheader("Land Surface Temperature")

        st.write(
            "Explore available Landsat-derived land surface "
            "temperature rasters."
        )

        lst_files = discover_rasters("LST")

        if lst_files:

            selected_lst = st.selectbox(
                "Select LST Raster",
                lst_files,
                format_func=lambda x: x.name,
                key="lst_select"
            )

            display_satellite_raster(
                selected_lst,
                "LST"
            )

        else:

            st.warning(
                "No LST GeoTIFF found. Export the processed "
                "Landsat LST raster from your existing workflow."
            )


# ============================================================
# 13. OSM BUILDING FOOTPRINT TAB
# ============================================================

with osm_tab:

    st.header("OpenStreetMap Building Footprint Intelligence")

    st.write(
        "Explore available building geometry datasets "
        "extracted from OpenStreetMap."
    )

    geojson_files = discover_geojson()

    if geojson_files:

        selected_geojson = st.selectbox(
            "Select Building Footprint Dataset",
            geojson_files,
            format_func=lambda x: x.name
        )

        display_osm_map(selected_geojson)

    else:

        st.warning(
            "No building footprint GeoJSON files were found. "
            "The existing CSV building dataset remains available "
            "in the Overview and Priority Analysis tabs."
        )


# ============================================================
# 14. PRIORITY ANALYSIS TAB
# ============================================================

with priority_tab:

    st.header("Building-Level Priority Analysis")

    st.caption(
        "This section displays the existing prototype building "
        "priority data and cool-roof simulation estimates."
    )

    if "priority_score_est" in filtered.columns:

        st.metric(
            "Mean Estimated Priority Score",
            f"{filtered['priority_score_est'].mean():.3f}"
        )

    else:

        st.info(
            "priority_score_est is not present in the main CSV."
        )

    top_n = st.slider(
        "Number of Buildings to Display",
        5,
        50,
        10,
        5
    )

    sort_column = "sim_kwh_saved"

    priority_columns = [
        "building_id",
        "location",
        "area_m2",
        "sim_kwh_saved",
        "sim_bill_savings_inr"
    ]

    if "priority_score_est" in filtered.columns:

        priority_columns.append("priority_score_est")

    st.subheader("Top Buildings by Estimated Savings")

    st.dataframe(
        filtered.sort_values(
            sort_column,
            ascending=False
        )[priority_columns].head(top_n).round(2),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Regional Building Statistics")

    regional_summary = (
        filtered.groupby("location")
        .agg(
            buildings=("building_id", "count"),
            total_area_m2=("area_m2", "sum"),
            estimated_kwh_saved=("sim_kwh_saved", "sum"),
            estimated_savings_inr=("sim_bill_savings_inr", "sum")
        )
        .reset_index()
    )

    st.dataframe(
        regional_summary.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Simulation Results CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="helioshield_simulation_results.csv",
        mime="text/csv"
    )


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.caption(
    "HelioShield | Bengaluru Urban Heat Intelligence Project | "
    "Cool-Roof Simulation Prototype"
)

st.caption(
    "Satellite-derived outputs are displayed from available "
    "preprocessed datasets. Electricity and financial savings "
    "are model estimates, not measured outcomes."
)
