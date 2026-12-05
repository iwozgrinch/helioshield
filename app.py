from pathlib import Path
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
st.set_page_config(page_title="HelioShield | Bengaluru Heat Intelligence", layout="wide")

CSS_LINES = [
    "<style>",
    "@import url('https://fonts.googleapis.com/css2?family=STIX+Two+Text:wght@400;600;700&display=swap');",
    "html, body, .stApp, [data-testid='stAppViewContainer'], [data-testid='stHeader'], [data-testid='stSidebar'],",
    "[data-testid='stMarkdownContainer'], [data-testid='stCaptionContainer'], [data-testid='stHeading'],",
    "[data-testid='stMetricValue'], [data-testid='stMetricLabel'], [data-testid='stAlert'],",
    "h1, h2, h3, h4, p, span, div, label, button, input, select, .stTabs [data-baseweb='tab'], .stTabs [data-baseweb='tab'] * {",
    f"font-family: {FONT_STACK} !important;",
    "}",
    ".block-container { padding-top: 2.2rem; padding-bottom: 2rem; }",
    "div[data-testid='stMetricValue'] { font-size: 1.75rem !important; }",
    ".hl { position:relative; display:inline-block; padding:0.04em 0.34em 0.08em 0.30em; margin:0 0.04em; color:#161616 !important; font-weight:600; z-index:1; white-space:nowrap; }",
    ".hl::before { content:''; position:absolute; left:-2px; right:-3px; top:12%; bottom:6%; z-index:-1; mix-blend-mode:multiply; border-radius:4px 6px 3px 5px; }",
    ".hl-maroon::before { background:rgba(148,34,68,.27); transform:rotate(-1deg) skewX(-5deg); }",
    ".hl-red::before { background:rgba(198,56,42,.27); transform:rotate(.8deg) skewX(-5deg); }",
    ".hl-rust::before { background:rgba(208,88,12,.28); transform:rotate(-.8deg) skewX(-5deg); }",
    ".hl-emerald::before { background:rgba(20,134,90,.27); transform:rotate(.7deg) skewX(-5deg); }",
    ".hl-forest::before { background:rgba(36,98,54,.29); transform:rotate(-.9deg) skewX(-5deg); }",
    ".hl-fresh::before { background:rgba(92,174,76,.29); transform:rotate(.6deg) skewX(-5deg); }",
    "</style>",
]
st.markdown("\\n".join(CSS_LINES), unsafe_allow_html=True)
PALETTE = {"maroon", "red", "rust", "emerald", "forest", "fresh"}

def hl(text, color="rust"):
    return f'<span class="hl hl-{color if color in PALETTE else "rust"}">{text}</span>'

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent if APP_DIR.name == "scripts" else APP_DIR
BASES = [APP_DIR, REPO_ROOT]
SUBDIRS = ["", "data", "data/processed", "data/raw", "data/satellite", "outputs",
           "outputs/maps", "outputs/rasters", "outputs/reports", "scripts"]

def find_asset(name):
    for base in BASES:
        for sub in SUBDIRS:
            p = (base / sub / name) if sub else (base / name)
            if p.exists() and p.is_file():
                return p
    return None

def find_ext(exts):
    found = []
    for base in BASES:
        if base.exists():
            for ext in exts:
                found.extend(p for p in base.rglob(f"*{ext}")
                             if p.is_file() and not any(x.startswith(".") for x in p.parts))
    return sorted(set(found))

@st.cache_data(show_spinner=False)
def load_csv(path):
    return pd.read_csv(path)

def make_grid(series, bins):
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy()
    if vals.size == 0:
        return np.zeros((bins, bins))
    n = bins * bins
    vals = vals[np.linspace(0, vals.size - 1, n).astype(int)] if vals.size >= n else np.resize(vals, n)
    return vals.reshape((bins, bins))

def colorize(data, stops):
    arr = np.asarray(data, dtype=float)
    valid = np.isfinite(arr)
    rgb = np.full((*arr.shape, 3), 225.0)
    if not valid.any():
        return rgb.astype(np.uint8), None, None
    lo, hi = np.nanpercentile(arr[valid], [2, 98])
    if hi <= lo:
        lo, hi = float(np.nanmin(arr[valid])), float(np.nanmax(arr[valid]))
        if hi <= lo:
            hi = lo + 1
    scaled = np.clip((arr - lo) / (hi - lo), 0, 1)
    positions = np.linspace(0, 1, len(stops))
    for ch in range(3):
        rgb[..., ch] = np.interp(scaled, positions, [c[ch] for c in stops])
    rgb[~valid] = 225
    return np.clip(rgb, 0, 255).astype(np.uint8), lo, hi

GREEN = [(165,0,38),(244,109,67),(255,255,191),(166,217,106),(26,152,80)]
BROWN = [(255,255,212),(254,217,142),(217,95,14),(102,37,6)]
HEAT = [(20,15,80),(120,30,100),(220,70,40),(255,190,60),(255,250,190)]

def show_profile(series, title, bins, ramp, legend):
    image, lo, hi = colorize(make_grid(series, bins), ramp)
    st.image(image, caption=title, use_container_width=True)
    if lo is not None:
        st.caption(f"{legend}: displayed range {lo:.4g} to {hi:.4g}. Footprint-derived profile, not a satellite raster.")

st.markdown(f"<h1>HelioShield — {hl('Bengaluru Urban Heat Intelligence','maroon')} &amp; {hl('Cool-Roof Simulation','emerald')}</h1>", unsafe_allow_html=True)
st.markdown(f"Area-wise {hl('OpenStreetMap','forest')} building footprint analytics across {hl('Peenya','rust')}, {hl('Whitefield','emerald')}, {hl('Electronic City','fresh')}, and {hl('HSR Layout','maroon')} with {hl('model estimates','red')} (no metered or GEE data).", unsafe_allow_html=True)
st.divider()

csv_path = find_asset("bengaluru_4areas_sim.csv")
if csv_path is None:
    st.error("Missing `bengaluru_4areas_sim.csv` in repository.")
    st.stop()
df = load_csv(str(csv_path)).copy()
if not {"location", "area_m2"}.issubset(df.columns):
    st.error("CSV must contain location and area_m2 columns.")
    st.stop()
df["area_m2"] = pd.to_numeric(df["area_m2"], errors="coerce")
df = df.dropna(subset=["location", "area_m2"])
df = df[df["area_m2"] > 0]
if df.empty:
    st.error("No valid building footprint records were found.")
    st.stop()
if "building_id" not in df.columns:
    df["building_id"] = [f"building_{i+1}" for i in range(len(df))]

st.sidebar.markdown(f"<h2>{hl('HelioShield Controls','maroon')}</h2>", unsafe_allow_html=True)
areas = ["All Areas"] + sorted(df["location"].astype(str).unique().tolist())
area_choice = st.sidebar.selectbox("Select Bengaluru Area", areas)
st.sidebar.divider()
st.sidebar.markdown(f"<h3>{hl('Cool-Roof Parameters','rust')}</h3>", unsafe_allow_html=True)
albedo_new = st.sidebar.slider("Proposed Cool-Roof Albedo", .30, .90, .70, .05)
albedo_old = st.sidebar.slider("Baseline Roof Albedo", .05, .50, .20, .05)
irradiance = st.sidebar.slider("Solar Irradiance (W/m²)", 300., 900., 550., 25.)
cooling_share = st.sidebar.slider("Cooling Load Share", .10, .80, .35, .05)
cop = st.sidebar.slider("Cooling System COP", 1.5, 5., 3., .1)
tariff = st.sidebar.slider("Electricity Tariff (INR/kWh)", 4., 14., 8., .5)
hours_yr = st.sidebar.slider("Cooling Hours / Year", 500., 3000., 1500., 100.)
st.sidebar.divider()
st.sidebar.markdown(f"<h3>{hl('Spatial Grid','forest')}</h3>", unsafe_allow_html=True)
grid_bins = st.sidebar.slider("Spatial Grid Bins", 10, 30, 18, 2)

filtered = df.copy() if area_choice == "All Areas" else df[df["location"].astype(str) == area_choice].copy()
if filtered.empty:
    st.warning("No buildings found for this selection.")
    st.stop()

# Original prototype calculation retained without changing its formula.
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
    st.markdown(f"<h2>Simulation Summary — {hl(area_choice,'rust')}</h2>", unsafe_allow_html=True)
    st.markdown(f"Projected {hl('annual electricity saved','emerald')}, {hl('bill savings','fresh')}, and {hl('roof area','maroon')} under {hl('prototype assumptions','red')}.", unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Buildings Analysed", f"{len(filtered):,}")
    c2.metric("Total Roof Area", f"{filtered['area_m2'].sum():,.0f} m²")
    c3.metric("Annual Savings", f"{filtered['sim_kwh_saved'].sum()/1000:,.2f} MWh")
    c4.metric("Bill Savings", f"₹{filtered['sim_bill_savings_inr'].sum():,.0f}")
    st.divider()
    reg = df.groupby("location", as_index=False).agg(buildings=("building_id","count"), total_area_m2=("area_m2","sum"))
    reg["est_mwh"] = (irradiance*d_alb*reg["total_area_m2"])/1000*cooling_share/cop*hours_yr/1000
    left,right = st.columns(2)
    with left:
        st.markdown("**Estimated Annual Savings by Area (MWh)**")
        st.bar_chart(reg.set_index("location")[["est_mwh"]], use_container_width=True)
    with right:
        st.markdown("**OSM Building Footprints by Area**")
        st.bar_chart(reg.set_index("location")[["buildings"]], use_container_width=True)
    for name, caption in [("bengaluru_comparison.png","Bengaluru Regional Comparison"),("peenya_overview.png","Peenya Spatial Overview")]:
        p = find_asset(name)
        if p is not None:
            st.image(str(p), caption=caption, use_container_width=True)

with t2:
    st.markdown(f"<h2>{hl('OpenStreetMap','forest')} Footprint Profile — {hl(area_choice,'maroon')}</h2>", unsafe_allow_html=True)
    st.markdown(f"Roof footprint areas in {hl('square meters','fresh')} projected to {hl('UTM Zone 43N (EPSG:32643)','rust')}.", unsafe_allow_html=True)
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Footprints", f"{len(filtered):,}")
    m2.metric("Mean Area", f"{filtered['area_m2'].mean():,.1f} m²")
    m3.metric("Median Area", f"{filtered['area_m2'].median():,.1f} m²")
    m4.metric("Max Area", f"{filtered['area_m2'].max():,.0f} m²")
    bins = [0,150,500,2000,np.inf]
    labels = ["<150 m²","150–500 m²","500–2,000 m²",">2,000 m²"]
    cat = filtered.copy()
    cat["size_class"] = pd.cut(cat["area_m2"], bins=bins, labels=labels)
    summary = cat.groupby("size_class", observed=False, as_index=False).agg(
        buildings=("building_id","count"), total_area_m2=("area_m2","sum"),
        est_mwh=("sim_kwh_saved", lambda x: x.sum()/1000))
    left,right = st.columns(2)
    with left:
        st.markdown("**Footprint Area Distribution (up to 95th percentile)**")
        clipped = cat["area_m2"].clip(upper=cat["area_m2"].quantile(.95))
        hist = pd.cut(clipped, bins=20).value_counts(sort=False)
        st.bar_chart(pd.DataFrame({"Buildings":hist.values}, index=hist.index.astype(str)), use_container_width=True)
    with right:
        st.markdown("**Roof Area by Size Class (×100,000 m²)**")
        st.bar_chart(summary.set_index("size_class")[["total_area_m2"]]/100000, use_container_width=True)
    st.dataframe(summary.round(2), use_container_width=True, hide_index=True)

    vectors = find_ext((".geojson",".gpkg"))
    if vectors and HAS_GPD:
        chosen = st.selectbox("Local Vector Footprints", vectors, format_func=lambda p:p.name)
        try:
            gdf = gpd.read_file(chosen)
            if not gdf.empty:
                if gdf.crs is None:
                    st.warning("Selected vector file has no CRS; it cannot safely be positioned on the map.")
                else:
                    mapped = gdf.head(2500).to_crs("EPSG:4326")
                    centers = mapped.geometry.centroid
                    points = pd.DataFrame({"lat":centers.y,"lon":centers.x}).dropna()
                    if not points.empty:
                        st.markdown("**Building footprint centroid map**")
                        st.map(points, latitude="lat", longitude="lon", use_container_width=True)
                        st.caption("Markers show footprint centroids, not polygon boundaries.")
        except Exception as exc:
            st.warning(f"Could not display the selected vector file: {exc}")
    elif vectors:
        st.info("Vector files were found, but GeoPandas is unavailable.")

with t3:
    st.markdown(f"<h2>{hl('NDVI','emerald')} / {hl('NDBI','rust')} / {hl('LST','red')} Spatial Views</h2>", unsafe_allow_html=True)
    st.markdown(f"Renders exported {hl('GeoTIFF','forest')} rasters when available; otherwise displays {hl('footprint spatial profiles','maroon')} from OSM records.", unsafe_allow_html=True)
    s1,s2,s3 = st.tabs(["NDVI","NDBI","LST"])
    tifs = find_ext((".tif",".tiff"))

    def show_layer(key, title, keywords, ramp, fallback_col, legend):
        matches = [p for p in tifs if any(k in p.stem.lower() for k in keywords)]
        if matches and HAS_RAS:
            selected = st.selectbox(f"{key} GeoTIFF", matches, format_func=lambda p:p.name, key=f"sel_{key}")
            try:
                with rasterio.open(selected) as src:
                    raw = src.read(1, out_shape=(min(src.height,900),min(src.width,900)),
                                   masked=True, resampling=Resampling.nearest)
                    arr = np.asarray(raw.filled(np.nan) if np.ma.isMaskedArray(raw) else raw, dtype=float)
                    arr[~np.isfinite(arr)] = np.nan
                    image,lo,hi = colorize(arr,ramp)
                    st.image(image, caption=f"{title} — {selected.name}", use_container_width=True)
                    if lo is not None:
                        st.caption(f"{legend}: raster display stretch {lo:.4g} to {hi:.4g}. Verify scale factors and physical units in source metadata.")
                return
            except Exception as exc:
                st.warning(f"Could not read raster {selected.name}: {exc}")
        elif matches:
            st.info("GeoTIFF files found, but Rasterio is unavailable. Showing the footprint-derived profile.")
        show_profile(filtered[fallback_col], f"{title} (Footprint Profile — {area_choice})",
                     grid_bins, ramp, legend)

    with s1:
        show_layer("NDVI","NDVI Vegetation Context",["ndvi"],GREEN,"built_up_idx","Profile value")
    with s2:
        show_layer("NDBI","NDBI Built-Up Context",["ndbi"],BROWN,"built_up_idx","Profile value")
    with s3:
        show_layer("LST","LST / Roof Heat Relief Proxy",["lst","land_surface_temperature"],HEAT,"heat_relief_kw","Estimated heat relief (kW)")

with t4:
    st.markdown(f"<h2>{hl('Priority Buildings','maroon')} &amp; {hl('CSV Export','emerald')}</h2>", unsafe_allow_html=True)
    top_n = st.slider("Top Buildings",5,50,15,5)
    wanted = ["building_id","location","area_m2","priority_score_est","heat_relief_kw","sim_kwh_saved","sim_bill_savings_inr","co2_avoided_kg"]
    columns = [c for c in wanted if c in filtered.columns]
    top_df = filtered.sort_values("sim_kwh_saved",ascending=False)[columns].head(top_n).round(2)
    st.dataframe(top_df,use_container_width=True,hide_index=True)
    st.download_button("Download Simulation CSV", data=filtered.to_csv(index=False).encode("utf-8"),
                       file_name="helioshield_simulation_results.csv", mime="text/csv")

st.divider()
st.markdown(f"HelioShield | {hl('Bengaluru Cool-Roof & Urban Heat Prototype','forest')}", unsafe_allow_html=True)

