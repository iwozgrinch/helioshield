from pathlib import Path
import io
import json
import numpy as np
import pandas as pd
import streamlit as st

# Optional libraries: the dashboard still runs if these are unavailable.
try:
    import rasterio
    RASTERIO_OK = True
except Exception:
    rasterio = None
    RASTERIO_OK = False

try:
    import plotly.express as px
    PLOTLY_OK = True
except Exception:
    px = None
    PLOTLY_OK = False

try:
    import pydeck as pdk
    PYDECK_OK = True
except Exception:
    pdk = None
    PYDECK_OK = False

# ============================================================
# HELIOSHIELD | SINGLE-FILE STREAMLIT DASHBOARD
# ============================================================

st.set_page_config(
    page_title="HelioShield | Bengaluru Urban Heat Intelligence",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
REGIONS = {
    "Peenya": "peenya",
    "Whitefield": "whitefield",
    "HSR Layout": "hsr_layout",
    "Electronic City": "electronic_city",
}
REGION_ORDER = list(REGIONS.items())

# Dark dashboard styling; sunshine butter yellow accent.
st.markdown("""
<style>
.stApp { background:#08090b; color:#e9edf1; }
[data-testid="stSidebar"] { background:#101216; border-right:1px solid #282b30; }
.block-container { padding-top:1.4rem; padding-bottom:2rem; max-width:1500px; }
h1,h2,h3 { color:#f4f1e8 !important; }
p, label, span, div { }
.hero {
  background:linear-gradient(115deg,#15191e,#0d1014);
  border:1px solid #34302a; border-left:5px solid #f4d878;
  border-radius:13px; padding:22px 26px; margin-bottom:18px;
}
.hero h1 { margin:0; font-size:2.05rem; color:#f4d878 !important; }
.hero p { margin:7px 0 0 0; color:#c4c8ce; }
.kicker { color:#f4d878; text-transform:uppercase; letter-spacing:2px;
          font-size:.72rem; font-weight:700; }
div[data-testid="stMetric"] {
  background:#12151a; border:1px solid #30343a; border-radius:11px;
  padding:13px 15px;
}
div[data-testid="stMetricLabel"] { color:#c6cbd1; }
div[data-testid="stMetricValue"] { color:#f4d878; }
hr { border-color:#30343a; }
[data-testid="stDataFrame"] { border:1px solid #30343a; border-radius:9px; }
.stButton button, .stDownloadButton button {
  background:#f4d878; color:#171717; border:0; font-weight:700;
}
.note { color:#aeb5bd; font-size:.86rem; }
.tag { color:#f4d878; font-weight:700; }
</style>
""", unsafe_allow_html=True)

# -------------------------- file discovery -------------------

def region_dirs(region_key):
    return [
        BASE_DIR / "data" / "processed" / region_key,
        BASE_DIR / "data" / "processed",
        BASE_DIR / "data" / region_key,
        BASE_DIR / "data" / "raw" / region_key,
        BASE_DIR / "data" / "raw",
        BASE_DIR / "outputs" / region_key,
        BASE_DIR / "outputs",
        BASE_DIR,
    ]

def find_csv(region_key, kind):
    names = {
        "indicators": [
            f"{region_key}_building_indicators.csv",
            f"{region_key}_building_metrics.csv",
        ],
        "priorities": [
            f"{region_key}_building_priorities.csv",
            f"{region_key}_priority_buildings.csv",
        ],
        "quality": [f"{region_key}_building_quality.csv"],
        "financial": [f"{region_key}_financial_analysis.csv"],
        "carbon": [f"{region_key}_carbon_analysis.csv"],
        "simulation": ["bengaluru_4areas_sim.csv"],
    }
    patterns = {
        "indicators": ["*building_indicators*.csv"],
        "priorities": ["*building_priorities*.csv"],
        "quality": ["*building_quality*.csv"],
        "financial": ["*financial_analysis*.csv"],
        "carbon": ["*carbon_analysis*.csv"],
        "simulation": ["*4areas*sim*.csv"],
    }
    for folder in region_dirs(region_key):
        for filename in names[kind]:
            path = folder / filename
            if path.is_file():
                return path
    for folder in region_dirs(region_key):
        if folder.is_dir():
            for pattern in patterns[kind]:
                matches = sorted(folder.glob(pattern))
                if matches:
                    # Avoid accidentally loading another region's file.
                    if kind == "simulation" or region_key in matches[0].name.lower():
                        return matches[0]
    return None

def find_raster(region_key, kind):
    if kind == "sentinel":
        exact = [
            f"{region_key}_sentinel_aligned_30m.tif",
            f"{region_key}_sentinel_aligned.tif",
            f"{region_key}_satellite_indices_2025.tif",
            f"{region_key}_sentinel.tif",
        ]
        patterns = ["*sentinel*aligned*.tif", "*satellite*indices*.tif", "*sentinel*.tif"]
    else:
        exact = [
            f"{region_key}_landsat_aligned_30m.tif",
            f"{region_key}_landsat_aligned.tif",
            f"{region_key}_landsat_lst_2025.tif",
            f"{region_key}_landsat.tif",
        ]
        patterns = ["*landsat*aligned*.tif", "*landsat*lst*.tif", "*landsat*.tif"]
    for folder in region_dirs(region_key):
        for name in exact:
            p = folder / name
            if p.is_file():
                return p
    for folder in region_dirs(region_key):
        if folder.is_dir():
            for pattern in patterns:
                found = sorted(folder.glob(pattern))
                if found:
                    return found[0]
    return None

def find_geojson(region_key):
    candidates = []
    for folder in region_dirs(region_key):
        if folder.is_dir():
            candidates += sorted(folder.glob("*.geojson"))
            candidates += sorted(folder.glob("*.json"))
    # Prefer region-named building files.
    candidates = [p for p in candidates if region_key in p.name.lower() and "building" in p.name.lower()]
    return candidates[0] if candidates else None

@st.cache_data(show_spinner=False)
def read_csv(path_string):
    return pd.read_csv(path_string)

def numeric(series):
    return pd.to_numeric(series, errors="coerce")

def first_existing_column(frame, names):
    for name in names:
        if name in frame.columns:
            return name
    return None

def load_region_data(region_key):
    paths = {k: find_csv(region_key, k) for k in ["indicators", "priorities", "quality", "financial", "carbon"]}
    frames = {k: (read_csv(str(v)) if v else None) for k, v in paths.items()}
    base = frames["indicators"]
    if base is None:
        # Compatibility with the original single combined simulation CSV.
        sim_path = find_csv(region_key, "simulation")
        if sim_path:
            sim = read_csv(str(sim_path))
            if "location" in sim.columns:
                match = sim["location"].astype(str).str.lower().str.replace(" ", "_")
                base = sim[match == region_key].copy()
            else:
                base = sim.copy()
    if base is None:
        return None, paths
    df = base.copy()
    for key in ["priorities", "quality", "financial", "carbon"]:
        other = frames[key]
        if other is None or "building_id" not in df.columns or "building_id" not in other.columns:
            continue
        extra = [c for c in other.columns if c == "building_id" or c not in df.columns]
        if key == "priorities" and "priority_score" in df.columns:
            extra = ["building_id"] + [c for c in extra if c != "building_id" and c not in df.columns]
        if len(extra) > 1:
            df = df.merge(other[extra].drop_duplicates("building_id"), on="building_id", how="left")
    return df, paths

# ---------------------------- raster helpers ------------------

@st.cache_data(show_spinner=False)
def read_raster(path_string):
    if not RASTERIO_OK:
        return None, None
    with rasterio.open(path_string) as src:
        arr = src.read(masked=True).astype("float32")
        descriptions = list(src.descriptions)
        meta = {
            "count": src.count, "crs": str(src.crs),
            "resolution": src.res, "descriptions": descriptions,
            "bounds": tuple(src.bounds),
            "nodata": src.nodata,
        }
    return arr, meta

def identify_index_bands(meta):
    descriptions = meta.get("descriptions", [])
    ndvi_band = ndbi_band = None
    for i, description in enumerate(descriptions):
        name = str(description or "").lower()
        if "ndvi" in name:
            ndvi_band = i
        elif "ndbi" in name:
            ndbi_band = i
    # The exported Sentinel stack in this project stores NDVI first, NDBI second
    # when band descriptions are absent.
    if ndvi_band is None and ndbi_band is None:
        if meta["count"] >= 2:
            ndvi_band, ndbi_band = 0, 1
        elif meta["count"] == 1:
            ndvi_band = 0
    return ndvi_band, ndbi_band

def raster_rgb(array, palette, vmin=None, vmax=None):
    data = np.ma.filled(array, np.nan).astype("float32")
    valid = np.isfinite(data)
    if not valid.any():
        return None
    lo = float(vmin) if vmin is not None else float(np.nanpercentile(data[valid], 2))
    hi = float(vmax) if vmax is not None else float(np.nanpercentile(data[valid], 98))
    if hi <= lo:
        hi = lo + 1e-6
    x = np.clip((data - lo) / (hi - lo), 0, 1)
    if palette == "ndvi":
        stops = [(0.0, (145, 70, 45)), (0.35, (220, 185, 90)), (0.65, (130, 175, 90)), (1.0, (25, 105, 55))]
    elif palette == "ndbi":
        stops = [(0.0, (45, 105, 120)), (0.5, (225, 220, 190)), (1.0, (125, 70, 45))]
    else:
        stops = [(0.0, (35, 20, 90)), (0.45, (190, 55, 65)), (0.75, (250, 145, 45)), (1.0, (250, 235, 125))]
    rgb = np.zeros((*data.shape, 3), dtype=np.uint8)
    for channel in range(3):
        vals = np.interp(x, [p[0] for p in stops], [p[1][channel] for p in stops])
        rgb[:, :, channel] = np.where(valid, vals, 12).astype("uint8")
    return rgb

def show_raster(path, title, band, palette, unit, limits=None):
    st.markdown(f"**{title}**")
    if path is None:
        st.info("Raster file not found in the repository folders.")
        return
    if not RASTERIO_OK:
        st.warning("Raster display needs rasterio, which is not available in this deployment.")
        st.caption(f"Found: {path.relative_to(BASE_DIR) if path.is_relative_to(BASE_DIR) else path.name}")
        return
    try:
        arr, meta = read_raster(str(path))
        if band is None or band >= meta["count"]:
            st.warning("Requested band is not present in this raster.")
            return
        layer = arr[band]
        values = layer.compressed()
        if not len(values):
            st.warning("This raster band has no valid pixels.")
            return
        rgb = raster_rgb(layer, palette, *(limits or (None, None)))
        st.image(rgb, use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Valid pixels", f"{len(values):,}")
        c2.metric(f"Mean ({unit})", f"{float(np.mean(values)):.3f}")
        c3.metric("CRS", meta["crs"])
        st.caption(f"Raster: {path.name} · Resolution: {meta['resolution']} · Band: {band + 1}")
    except Exception as exc:
        st.error(f"Could not read {title}: {exc}")

# ------------------------------- interface --------------------

st.markdown("""
<div class="hero">
  <div class="kicker">Bengaluru · Urban climate analytics</div>
  <h1>HELIOSHIELD</h1>
  <p>Satellite-derived urban heat intelligence and cool-roof intervention planning</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("## Study controls")
region_label = st.sidebar.selectbox("Study region", list(REGIONS.keys()))
region_key = REGIONS[region_label]
df, data_paths = load_region_data(region_key)

if df is None or df.empty:
    st.error(
        f"No building indicator CSV was found for {region_label}. "
        "Upload/commit the processed CSVs under data/processed (see file checklist below)."
    )
    st.markdown("### Expected regional files")
    st.code(
        f"data/processed/{region_key}/{region_key}_building_indicators.csv\n"
        f"data/processed/{region_key}/{region_key}_building_priorities.csv\n"
        f"data/processed/{region_key}/{region_key}_building_quality.csv\n"
        f"data/processed/{region_key}/{region_key}_financial_analysis.csv\n"
        f"data/processed/{region_key}/{region_key}_carbon_analysis.csv"
    )
    st.stop()

# Normalise numeric fields and gracefully handle alternate field names.
aliases = {
    "mean_lst_c": ["mean_lst_c", "mean_lst", "lst_mean_c"],
    "mean_ndvi": ["mean_ndvi", "ndvi_mean"],
    "mean_ndbi": ["mean_ndbi", "ndbi_mean"],
    "priority_score": ["priority_score", "priority_score_est", "score"],
    "priority_category": ["priority_category", "priority_level", "category"],
    "data_quality": ["data_quality", "quality_class", "quality_flags"],
    "building_area_m2": ["building_area_m2", "area_m2", "footprint_area_m2"],
}
for target, choices in aliases.items():
    if target not in df.columns:
        source = first_existing_column(df, choices)
        if source:
            df[target] = df[source]

for col in ["mean_lst_c", "mean_ndvi", "mean_ndbi", "priority_score", "building_area_m2"]:
    if col in df.columns:
        df[col] = numeric(df[col])

if "priority_category" not in df.columns:
    if "priority_score" in df.columns:
        score = df["priority_score"]
        df["priority_category"] = np.select(
            [score >= 70, score >= 50, score >= 30],
            ["Very High", "High", "Moderate"], default="Low"
        )
    else:
        df["priority_category"] = "Not Assessed"

if "data_quality" not in df.columns:
    df["data_quality"] = "Not classified"

# Sidebar filters.
if "priority_score" in df.columns and df["priority_score"].notna().any():
    pmin, pmax = float(df["priority_score"].min()), float(df["priority_score"].max())
    if pmin == pmax:
        pmax = pmin + 0.1
    priority_range = st.sidebar.slider("Priority score", pmin, pmax, (pmin, pmax))
else:
    priority_range = (0.0, 100.0)

if "mean_lst_c" in df.columns and df["mean_lst_c"].notna().any():
    tmin, tmax = float(df["mean_lst_c"].min()), float(df["mean_lst_c"].max())
    if tmin == tmax:
        tmin, tmax = tmin - 0.1, tmax + 0.1
    lst_range = st.sidebar.slider("Land surface temperature (°C)", tmin, tmax, (tmin, tmax))
else:
    lst_range = None

quality_values = sorted(df["data_quality"].dropna().astype(str).unique().tolist())
quality_filter = st.sidebar.multiselect("Data quality", quality_values, default=quality_values)

mask = pd.Series(True, index=df.index)
if "priority_score" in df.columns:
    mask &= df["priority_score"].between(*priority_range) | df["priority_score"].isna()
if lst_range and "mean_lst_c" in df.columns:
    mask &= df["mean_lst_c"].between(*lst_range) | df["mean_lst_c"].isna()
if quality_filter:
    mask &= df["data_quality"].astype(str).isin(quality_filter)
filtered = df.loc[mask].copy()

st.caption(f"Selected region: **{region_label}** · Records loaded: {len(df):,} · Records after filters: {len(filtered):,}")

# KPI row.
st.markdown("## Study area overview")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Buildings analysed", f"{len(filtered):,}")
high_count = filtered["priority_category"].isin(["High", "Very High"]).sum()
k2.metric("High / very-high priority", f"{high_count:,}")
mean_lst = filtered["mean_lst_c"].mean() if "mean_lst_c" in filtered else np.nan
k3.metric("Mean LST", f"{mean_lst:.2f} °C" if pd.notna(mean_lst) else "N/A")
mean_priority = filtered["priority_score"].mean() if "priority_score" in filtered else np.nan
k4.metric("Mean priority score", f"{mean_priority:.1f}/100" if pd.notna(mean_priority) else "N/A")

k5, k6, k7 = st.columns(3)
mean_ndvi = filtered["mean_ndvi"].mean() if "mean_ndvi" in filtered else np.nan
mean_ndbi = filtered["mean_ndbi"].mean() if "mean_ndbi" in filtered else np.nan
k5.metric("Mean NDVI", f"{mean_ndvi:.3f}" if pd.notna(mean_ndvi) else "N/A")
k6.metric("Mean NDBI", f"{mean_ndbi:.3f}" if pd.notna(mean_ndbi) else "N/A")
area_total = filtered["building_area_m2"].sum() if "building_area_m2" in filtered else np.nan
k7.metric("Total building footprint", f"{area_total:,.0f} m²" if pd.notna(area_total) else "N/A")

# Tabs.
tab_overview, tab_satellite, tab_priority, tab_data, tab_method = st.tabs([
    "Overview", "Satellite intelligence", "Priority analysis", "Data & downloads", "Methodology"
])

with tab_overview:
    left, right = st.columns(2)
    with left:
        st.markdown("### Priority distribution")
        counts = filtered["priority_category"].value_counts().reindex(
            ["Very High", "High", "Moderate", "Low", "Not Assessed"], fill_value=0
        )
        if PLOTLY_OK:
            chart_df = counts.rename_axis("Priority").reset_index(name="Buildings")
            fig = px.bar(chart_df, x="Priority", y="Buildings", color="Priority",
                         color_discrete_map={"Very High":"#bd5555","High":"#d98a48",
                                             "Moderate":"#d9bd63","Low":"#579477",
                                             "Not Assessed":"#737b84"})
            fig.update_layout(template="plotly_dark", paper_bgcolor="#08090b",
                              plot_bgcolor="#08090b", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.dataframe(counts.rename("Buildings"))
    with right:
        st.markdown("### Regional indicator summary")
        summary_cols = [c for c in ["mean_lst_c", "mean_ndvi", "mean_ndbi", "priority_score"] if c in filtered]
        if summary_cols:
            st.dataframe(filtered[summary_cols].describe().T.round(3), use_container_width=True)
        else:
            st.info("Indicator columns are not present in this CSV.")
    st.markdown("### Highest-priority buildings")
    sort_col = "priority_score" if "priority_score" in filtered.columns else (
        "mean_lst_c" if "mean_lst_c" in filtered.columns else None
    )
    if sort_col:
        display_cols = [c for c in [
            "building_id", "building_area_m2", "mean_lst_c", "mean_ndvi",
            "mean_ndbi", "priority_score", "priority_category", "data_quality"
        ] if c in filtered.columns]
        st.dataframe(filtered.sort_values(sort_col, ascending=False)[display_cols].head(20).round(3),
                     use_container_width=True, hide_index=True)
    else:
        st.info("No priority score field was found.")

with tab_satellite:
    st.markdown("### Satellite-derived spatial indicators")
    st.markdown(
        "The maps below are rendered from the exported GeoTIFFs found in your repository. "
        "The CSV metrics above are building-level summaries."
    )
    landsat_path = find_raster(region_key, "landsat")
    sentinel_path = find_raster(region_key, "sentinel")
    ndvi_band = ndbi_band = None
    if sentinel_path and RASTERIO_OK:
        try:
            _, sentinel_meta = read_raster(str(sentinel_path))
            ndvi_band, ndbi_band = identify_index_bands(sentinel_meta)
        except Exception as exc:
            st.warning(f"Could not inspect Sentinel raster metadata: {exc}")
    a, b = st.columns(2)
    with a:
        show_raster(landsat_path, "Land Surface Temperature (Landsat)", 0, "thermal", "stored raster units")
    with b:
        show_raster(sentinel_path, "NDVI (Sentinel-2)", ndvi_band, "ndvi", "NDVI", (-1, 1))
    c, d = st.columns(2)
    with c:
        show_raster(sentinel_path, "NDBI (Sentinel-2)", ndbi_band, "ndbi", "NDBI", (-1, 1))
    with d:
        st.markdown("**Satellite raster metadata**")
        for label, path in [("Landsat", landsat_path), ("Sentinel-2", sentinel_path)]:
            if path:
                st.success(f"{label}: {path.name}")
            else:
                st.warning(f"{label}: raster not found")
    st.warning(
        "Important: the Landsat raster is displayed using its stored values. "
        "Only label it as °C if the exported GeoTIFF has already been converted to Celsius. "
        "Resampling thermal data to 30 m does not create native 30 m thermal detail."
    )

with tab_priority:
    st.markdown("### Building-level priority records")
    if "priority_score" in filtered.columns:
        sort_priority = filtered.sort_values("priority_score", ascending=False)
    else:
        sort_priority = filtered
    st.dataframe(sort_priority, use_container_width=True, hide_index=True)
    st.markdown("### Priority model")
    st.write("Thermal conditions: **50%** · Vegetation deficit: **30%** · Built-up intensity: **20%**")
    st.caption("Priority categories: Very High ≥70; High 50–<70; Moderate 30–<50; Low <30. Scores are normalised within each region.")

with tab_data:
    st.markdown("### Dataset availability")
    availability = []
    for key, path in data_paths.items():
        availability.append({"Dataset": key.replace("_", " ").title(),
                             "Status": "Available" if path else "Not found",
                             "File": path.name if path else "—"})
    availability += [
        {"Dataset": "Landsat raster", "Status": "Available" if landsat_path else "Not found",
         "File": landsat_path.name if landsat_path else "—"},
        {"Dataset": "Sentinel raster", "Status": "Available" if sentinel_path else "Not found",
         "File": sentinel_path.name if sentinel_path else "—"},
    ]
    st.dataframe(pd.DataFrame(availability), use_container_width=True, hide_index=True)
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered building data (CSV)", csv_bytes,
                       file_name=f"helioshield_{region_key}_filtered.csv",
                       mime="text/csv", use_container_width=False)
    st.markdown("### Loaded source columns")
    st.code(", ".join(map(str, df.columns)))
    st.caption("This app reads existing processed outputs; it does not re-run Google Earth Engine exports.")

with tab_method:
    st.markdown("### Satellite data and index calculations")
    st.markdown("""
**Landsat 8/9 Collection 2 Level-2 — land surface temperature**

`LST (°C) = ST_B10 × 0.00341802 + 149 − 273.15`

Quality screening in the upstream processing uses `QA_PIXEL` and `QA_RADSAT`.

**Sentinel-2 Surface Reflectance Harmonized**

- **NDVI** = `(B8 − B4) / (B8 + B4)`
- **NDBI** = `(B11 − B8) / (B11 + B8)`
- Retained Scene Classification Layer classes: `4, 5, 6, 7`

**Spatial processing**

- Projected CRS: `EPSG:32643`
- Common aligned output grid: `30 metres`
- Landsat building buffer: `100 metres`
- Sentinel building buffer: `30 metres`

**Priority methodology**

| Indicator | Weight |
|---|---:|
| Thermal | 50% |
| Vegetation deficit | 30% |
| Built-up intensity | 20% |
""")
    st.warning("""
Landsat thermal data have approximately 100 m native spatial resolution. A 30 m aligned output grid is for common-grid analysis and does not add thermal detail. Building buffer statistics represent surrounding conditions, not direct rooftop temperature. NDVI/NDBI are spectral indicators, not perfect land-cover classifications. Energy and carbon figures, where present in the source CSVs, are model estimates.
""")

st.divider()
st.markdown(
    "<div class='note'>HELIOSHIELD · Bengaluru, India · Research prototype · "
    "Satellite-derived indicators and planning estimates, not field-certified measurements.</div>",
    unsafe_allow_html=True
)

