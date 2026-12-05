
import argparse
import json
from pathlib import Path

import geopandas as gpd
import osmnx as ox


ROOT = Path(__file__).resolve().parent.parent

CONFIG_FILE = ROOT / "config" / "regions.json"
BOUNDARY_DIR = ROOT / "data" / "raw" / "regions"
DATA_DIR = ROOT / "data" / "raw"


def load_config():

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def download_buildings(region_id, config):

    regions = config["regions"]

    if region_id not in regions:
        raise ValueError(f"Unknown region: {region_id}")

    region = regions[region_id]

    boundary_file = (
        BOUNDARY_DIR / f"{region_id}_aoi.geojson"
    )

    if not boundary_file.exists():
        raise FileNotFoundError(
            f"AOI not found: {boundary_file}\n"
            f"Run region_manager.py first."
        )

    print("\n" + "=" * 60)
    print("HELIO SHIELD - BUILDING DATA COLLECTION")
    print("=" * 60)

    print("Region:", region["name"])
    print("Loading study boundary...")

    boundary = gpd.read_file(boundary_file).to_crs(
        "EPSG:4326"
    )

    ox.settings.timeout = 180

    print("Querying OpenStreetMap...")

    buildings = ox.features_from_polygon(
        boundary.geometry.iloc[0],
        tags={"building": True}
    )

    if buildings.empty:
        raise ValueError(
            f"No building footprints found for {region_id}"
        )

    print("Raw OSM features:", len(buildings))

    # Retain polygon building geometries only.
    buildings = buildings[
        buildings.geometry.geom_type.isin(
            ["Polygon", "MultiPolygon"]
        )
    ].copy()

    if buildings.empty:
        raise ValueError(
            "No polygon building footprints found."
        )

    # Keep original OSM index before resetting.
    buildings = buildings.reset_index()

    # Create stable, region-prefixed identifiers.
    if not {"element", "id"}.issubset(buildings.columns):
        raise ValueError(
            "OSM element/id columns missing. "
            "Cannot create traceable building identifiers."
        )

    buildings["building_id"] = (
        region_id
        + "_"
        + buildings["element"].astype(str)
        + "_"
        + buildings["id"].astype(str)
    )

    # Project to metric CRS for footprint area.
    projected = buildings.to_crs(config["crs"])

    buildings["footprint_area_m2"] = (
        projected.geometry.area
    )

    # Add region metadata.
    buildings["region_id"] = region_id
    buildings["region_name"] = region["name"]

    # Remove invalid or empty geometries.
    valid = (
        buildings.geometry.notna()
        & ~buildings.geometry.is_empty
        & buildings.geometry.is_valid
        & (buildings["footprint_area_m2"] > 0)
    )

    invalid_count = int((~valid).sum())

    buildings = buildings.loc[valid].copy()

    if buildings.empty:
        raise ValueError(
            "No valid building footprints remain after cleaning."
        )

    # Save new regions in separate folders.
    if region_id == "peenya":
        output_dir = DATA_DIR / "raw" / "buildings"
    else:
        output_dir = DATA_DIR / region_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir / f"{region_id}_buildings.geojson"
    )

    # GeoJSON uses geographic coordinates.
    buildings = buildings.to_crs("EPSG:4326")

    buildings.to_file(
        output_file,
        driver="GeoJSON"
    )

    print("\nBUILDING DATA SUMMARY")
    print("-" * 45)

    print("Region:", region_id)
    print("Valid building footprints:", len(buildings))
    print("Removed invalid features:", invalid_count)
    print(
        "Unique building IDs:",
        buildings["building_id"].nunique()
    )
    print(
        "Total footprint area (m2):",
        round(buildings["footprint_area_m2"].sum(), 2)
    )
    print("CRS:", buildings.crs)
    print("Saved:", output_file)

    if not buildings["building_id"].is_unique:
        raise ValueError(
            "Duplicate building IDs detected."
        )

    print("\nBUILDING COLLECTION COMPLETE")


def main():

    parser = argparse.ArgumentParser(
        description="HelioShield regional building downloader"
    )

    parser.add_argument(
        "--region",
        required=True,
        help="peenya, whitefield, hsr_layout or electronic_city"
    )

    args = parser.parse_args()

    config = load_config()

    download_buildings(
        args.region,
        config
    )


if __name__ == "__main__":
    main()
