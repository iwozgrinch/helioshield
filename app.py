
    
  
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

