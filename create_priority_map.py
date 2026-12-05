
import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pydeck as pdk


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

REGIONS = [
    "peenya",
    "whitefield",
    "hsr_layout",
    "electronic_city",
]

GEOMETRY_SIMPLIFY_METRES = 1.5

PRIORITY_COLOURS = {
    "Very High": [220, 38, 38, 190],
    "High": [249, 115, 22, 190],
    "Moderate": [250, 204, 21, 190],
    "Low": [34, 197, 94, 190],
    "Not Assessed": [130, 130, 130, 150],
}

CONFIDENCE_COLOURS = {
    "High": [34, 197, 94, 190],
    "Moderate": [250, 204, 21, 190],
    "Low": [239, 68, 68, 190],
    "Not Available": [130, 130, 130, 150],
}

PRIORITY_COLUMNS = [
    "building_id",
    "priority_score",
    "priority_category",
    "mean_lst_c",
    "mean_ndvi",
    "mean_ndbi",
]


def get_region_files(region):

    if region == "peenya":

        return (
            ROOT / "data/raw/buildings/peenya_buildings.geojson",
            ROOT / "data/processed/peenya_building_priorities.csv",
            ROOT / "data/raw/regions/peenya_aoi.geojson",
        )

    return (
        ROOT / f"data/raw/{region}/{region}_buildings.geojson",
        ROOT / f"data/processed/{region}/{region}_building_priorities.csv",
        ROOT / f"data/raw/regions/{region}_aoi.geojson",
    )


def validate_files(*files):

    for path in files:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )


def load_priorities(path):

    available = pd.read_csv(
        path,
        nrows=0
    ).columns.tolist()

    required = [
        "building_id",
        "priority_score",
        "priority_category",
    ]

    missing = [
        col for col in required
        if col not in available
    ]

    if missing:
        raise ValueError(
            f"Missing priority columns: {missing}"
        )

    selected = [
        col for col in PRIORITY_COLUMNS
        if col in available
    ]

    if "quality_class" in available:
        selected.append("quality_class")

    elif "data_quality" in available:
        selected.append("data_quality")

    priorities = pd.read_csv(
        path,
        usecols=selected
    )

    priorities["building_id"] = (
        priorities["building_id"].astype(str)
    )

    if "quality_class" not in priorities.columns:

        if "data_quality" in priorities.columns:

            priorities["quality_class"] = (
                priorities["data_quality"]
                .fillna("Not Available")
                .astype(str)
                .str.strip()
                .str.title()
            )

        else:

            priorities["quality_class"] = "Not Available"

    priorities["quality_class"] = (
        priorities["quality_class"]
        .fillna("Not Available")
        .astype(str)
        .str.strip()
        .str.title()
        .replace({
            "Nan": "Not Available",
            "None": "Not Available",
            "Not Assessed": "Not Available",
        })
    )

    priorities["priority_category"] = (
        priorities["priority_category"]
        .fillna("Not Assessed")
        .astype(str)
        .str.strip()
        .str.title()
    )

    return priorities


def reconstruct_peenya_ids(buildings):

    indicator_path = (
        ROOT / "data/processed/peenya_building_indicators.csv"
    )

    if not indicator_path.exists():
        raise FileNotFoundError(
            f"Peenya indicator file not found: {indicator_path}"
        )

    indicators = pd.read_csv(indicator_path)

    required = [
        "building_id",
        "building_area_m2",
    ]

    if not all(col in indicators.columns for col in required):
        raise ValueError(
            "Peenya indicators do not contain required mapping columns."
        )

    if "footprint_area_m2" not in buildings.columns:
        raise ValueError(
            "Peenya GeoJSON does not contain footprint_area_m2."
        )

    if len(buildings) != len(indicators):
        raise ValueError(
            "Peenya footprint and indicator row counts differ. "
            "Cannot safely reconstruct IDs."
        )

    geojson_areas = buildings[
        "footprint_area_m2"
    ].to_numpy(dtype=float)

    indicator_areas = indicators[
        "building_area_m2"
    ].to_numpy(dtype=float)

    matches = np.isclose(
        geojson_areas,
        indicator_areas,
        rtol=1e-9,
        atol=1e-6,
        equal_nan=False
    )

    if not matches.all():

        raise ValueError(
            f"Peenya ID reconstruction failed: "
            f"{(~matches).sum()} footprint areas do not match."
        )

    buildings = buildings.copy()

    buildings["building_id"] = (
        indicators["building_id"].astype(str).to_numpy()
    )

    print(
        f"Verified Peenya ID mapping: {matches.sum():,}/{len(matches):,}"
    )

    return buildings


def prepare_building_ids(buildings, region):

    if region == "peenya":

        return reconstruct_peenya_ids(buildings)

    if "building_id" not in buildings.columns:

        raise ValueError(
            f"{region} GeoJSON does not contain building_id."
        )

    buildings = buildings.copy()

    buildings["building_id"] = (
        buildings["building_id"].astype(str)
    )

    return buildings


def create_geojson(gdf):

    features = []

    columns = [
        "building_id",
        "priority_score",
        "priority_category",
        "quality_class",
        "mean_lst_c",
        "mean_ndvi",
        "mean_ndbi",
    ]

    for _, row in gdf.iterrows():

        geometry = row.geometry

        if geometry is None or geometry.is_empty:
            continue

        properties = {}

        for col in columns:

            if col not in row.index:
                continue

            value = row[col]

            if pd.isna(value):
                value = None

            elif hasattr(value, "item"):
                value = value.item()

            properties[col] = value

        features.append({
            "type": "Feature",
            "geometry": geometry.__geo_interface__,
            "properties": properties,
        })

    return {
        "type": "FeatureCollection",
        "features": features,
    }


def get_tooltip():

    return {
        "html": """
        <b>Building ID:</b> {building_id}<br/>
        <b>Priority:</b> {priority_category}<br/>
        <b>Priority Score:</b> {priority_score}<br/>
        <b>Data Confidence:</b> {quality_class}<br/>
        <b>Mean LST:</b> {mean_lst_c}<br/>
        <b>Mean NDVI:</b> {mean_ndvi}<br/>
        <b>Mean NDBI:</b> {mean_ndbi}
        """,
        "style": {
            "backgroundColor": "#1f2937",
            "color": "white",
            "fontSize": "12px",
            "padding": "8px",
        },
    }


def create_map_layer(geojson_data, colour_mapping, property_name):

    map_data = json.loads(
        json.dumps(geojson_data)
    )

    for feature in map_data["features"]:

        category = feature["properties"].get(
            property_name,
            "Not Available"
        )

        feature["properties"]["fill_color"] = (
            colour_mapping.get(
                category,
                colour_mapping.get(
                    "Not Available",
                    [130, 130, 130, 150]
                )
            )
        )

    return pdk.Layer(
        "GeoJsonLayer",
        data=map_data,
        pickable=True,
        stroked=True,
        filled=True,
        extruded=False,
        get_fill_color="properties.fill_color",
        get_line_color=[55, 65, 81, 100],
        line_width_min_pixels=0.2,
        get_line_width=0.5,
        auto_highlight=True,
    )


def generate_map(
    geojson_data,
    view_state,
    output_path,
    colour_mapping,
    property_name
):

    layer = create_map_layer(
        geojson_data,
        colour_mapping,
        property_name
    )

    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip=get_tooltip(),
        map_style="light",
    )

    deck.to_html(
        str(output_path),
        open_browser=False
    )


def main():

    parser = argparse.ArgumentParser(
        description="Generate HelioShield regional maps."
    )

    parser.add_argument(
        "--region",
        required=True,
        choices=REGIONS
    )

    args = parser.parse_args()

    region = args.region

    print("\nHELIO SHIELD - OPTIMIZED REGIONAL MAP GENERATION")
    print("=" * 60)

    print(f"Region: {region}")

    buildings_file, priorities_file, aoi_file = (
        get_region_files(region)
    )

    validate_files(
        buildings_file,
        priorities_file,
        aoi_file
    )

    print("\nLoading building footprints...")

    buildings = gpd.read_file(buildings_file)

    print(f"Building footprints: {len(buildings):,}")

    print("\nPreparing building identifiers...")

    buildings = prepare_building_ids(
        buildings,
        region
    )

    if buildings["building_id"].duplicated().any():
        raise ValueError(
            "Duplicate building IDs found in footprints."
        )

    print("\nLoading priority records...")

    priorities = load_priorities(priorities_file)

    print(f"Priority records: {len(priorities):,}")

    if priorities["building_id"].duplicated().any():
        raise ValueError(
            "Duplicate building IDs found in priority CSV."
        )

    print("\nJoining building and priority records...")

    merged = buildings.merge(
        priorities,
        on="building_id",
        how="left",
        validate="one_to_one"
    )

    unmatched = merged["priority_score"].isna().sum()

    print(f"Matched buildings: {len(merged) - unmatched:,}")
    print(f"Unmatched buildings: {unmatched:,}")

    if unmatched > 0:
        print(
            "WARNING: Some buildings have no priority record."
        )

    if merged.empty:
        raise ValueError("No buildings available for mapping.")

    if region == "peenya" and unmatched != 0:
        raise ValueError(
            "Peenya mapping is incomplete. Map generation stopped."
        )

    merged["priority_category"] = (
        merged["priority_category"]
        .fillna("Not Assessed")
        .astype(str)
        .str.strip()
        .str.title()
    )

    merged["quality_class"] = (
        merged["quality_class"]
        .fillna("Not Available")
        .astype(str)
        .str.strip()
        .str.title()
        .replace({
            "Nan": "Not Available",
            "None": "Not Available",
            "Not Assessed": "Not Available",
        })
    )

    print("\nPreparing geometries...")

    if merged.crs is None:
        raise ValueError(
            "Building footprints have no CRS."
        )

    merged = merged.to_crs(epsg=32643)

    merged["geometry"] = merged.geometry.simplify(
        GEOMETRY_SIMPLIFY_METRES,
        preserve_topology=True
    )

    merged = merged.to_crs(epsg=4326)

    print("Geometry simplification completed.")

    print("\nCreating GeoJSON...")

    geojson_data = create_geojson(merged)

    print(
        f"GeoJSON features: {len(geojson_data['features']):,}"
    )

    aoi = gpd.read_file(aoi_file)

    if aoi.empty:
        raise ValueError("AOI file is empty.")

    aoi = aoi.to_crs(epsg=4326)

    centre = aoi.geometry.union_all().centroid

    view_state = pdk.ViewState(
        latitude=centre.y,
        longitude=centre.x,
        zoom=11,
        pitch=0,
        bearing=0,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    priority_output = (
        OUTPUT_DIR / f"{region}_priority_map.html"
    )

    confidence_output = (
        OUTPUT_DIR / f"{region}_confidence_map.html"
    )

    print("\nGenerating priority map...")

    generate_map(
        geojson_data,
        view_state,
        priority_output,
        PRIORITY_COLOURS,
        "priority_category"
    )

    print(f"Saved: {priority_output}")

    print("\nGenerating confidence map...")

    generate_map(
        geojson_data,
        view_state,
        confidence_output,
        CONFIDENCE_COLOURS,
        "quality_class"
    )

    print(f"Saved: {confidence_output}")

    print("\nMAP GENERATION SUMMARY")
    print("-" * 60)

    print(f"Region: {region}")
    print(f"Total buildings: {len(merged):,}")
    print(f"Matched: {len(merged) - unmatched:,}")
    print(f"Unmatched: {unmatched:,}")

    print(
        f"Priority map size: "
        f"{priority_output.stat().st_size / (1024 * 1024):.2f} MB"
    )

    print(
        f"Confidence map size: "
        f"{confidence_output.stat().st_size / (1024 * 1024):.2f} MB"
    )

    print("\nMap generation completed successfully.")


if __name__ == "__main__":
    main()
