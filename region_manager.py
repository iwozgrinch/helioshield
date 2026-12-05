
import argparse
import json
from pathlib import Path

import geopandas as gpd
import osmnx as ox

from shapely.geometry import Point
from pyproj import Transformer


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

CONFIG_FILE = ROOT / "config" / "regions.json"

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

BOUNDARY_DIR = DATA_RAW / "regions"


# --------------------------------------------------
# LOAD CONFIGURATION
# --------------------------------------------------

def load_config():

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Configuration not found: {CONFIG_FILE}"
        )

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# COORDINATE TRANSFORMERS
# --------------------------------------------------

def get_transformers():

    forward = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:32643",
        always_xy=True
    )

    backward = Transformer.from_crs(
        "EPSG:32643",
        "EPSG:4326",
        always_xy=True
    )

    return forward, backward


# --------------------------------------------------
# GENERATE REGION BOUNDARY
# --------------------------------------------------

def generate_boundary(region_id, region, config):

    forward, backward = get_transformers()

    radius = config["study_radius_m"]

    print(f"\nGenerating boundary: {region['name']}")

    # Existing Peenya reference point is preserved.
    if region_id == "peenya":

        lon = region["center"]["longitude"]
        lat = region["center"]["latitude"]

        x, y = forward.transform(lon, lat)

        center = Point(x, y)

    else:

        print("Geocoding locality:", region["place_query"])

        ox.settings.timeout = 180

        locality = ox.geocode_to_gdf(
            region["place_query"]
        )

        if locality.empty:
            raise ValueError(
                f"No locality polygon found for {region_id}"
            )

        locality = locality.to_crs("EPSG:32643")

        # Use an interior representative point rather
        # than relying on a possibly external centroid.
        center = locality.geometry.iloc[0].representative_point()

        print("Geocoded locality area:",
              round(locality.geometry.iloc[0].area / 1e6, 3),
              "km2")

    # Create a 5 km circular study zone in metres.
    boundary_projected = center.buffer(radius)

    # Convert back to geographic coordinates.
    boundary_geographic = gpd.GeoDataFrame(
        {
            "region_id": [region_id],
            "region_name": [region["name"]],
            "radius_m": [radius],
            "boundary_method": [
                region["boundary_method"]
            ]
        },
        geometry=[boundary_projected],
        crs="EPSG:32643"
    ).to_crs("EPSG:4326")

    BOUNDARY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        BOUNDARY_DIR / f"{region_id}_aoi.geojson"
    )

    boundary_geographic.to_file(
        output_file,
        driver="GeoJSON"
    )

    lon, lat = backward.transform(
        center.x,
        center.y
    )

    print("Boundary saved:", output_file)
    print("Center longitude:", round(lon, 6))
    print("Center latitude:", round(lat, 6))
    print("Radius:", radius, "m")
    print(
        "Study area:",
        round(boundary_projected.area / 1e6, 3),
        "km2"
    )

    return output_file


# --------------------------------------------------
# PREPARE REGION DIRECTORIES
# --------------------------------------------------

def prepare_directories(region_id):

    for directory in [
        DATA_RAW / region_id,
        DATA_PROCESSED / region_id,
        OUTPUTS / region_id
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    print("Directories prepared:", region_id)


# --------------------------------------------------
# PREPARE ONE REGION
# --------------------------------------------------

def prepare_region(region_id, config):

    regions = config["regions"]

    if region_id not in regions:
        raise ValueError(
            f"Unknown region: {region_id}"
        )

    region = regions[region_id]

    print("\n" + "=" * 60)
    print("HELIO SHIELD - REGIONAL MANAGER")
    print("=" * 60)

    print("Region:", region["name"])
    print("Status:", region["status"])

    prepare_directories(region_id)

    boundary_file = generate_boundary(
        region_id,
        region,
        config
    )

    print("\nREGION PREPARATION COMPLETE")
    print("Region:", region_id)
    print("Boundary:", boundary_file)

    if region.get("preserve_legacy_data", False):

        print(
            "\nNOTICE: Existing Peenya datasets "
            "have not been moved or modified."
        )

    return boundary_file


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="HelioShield Regional Manager"
    )

    parser.add_argument(
        "--region",
        required=True,
        help="peenya, whitefield, hsr_layout, electronic_city or all"
    )

    args = parser.parse_args()

    config = load_config()

    if args.region == "all":

        for region_id in config["regions"]:

            try:
                prepare_region(region_id, config)

            except Exception as error:

                print(
                    f"\nERROR preparing {region_id}: {error}"
                )

    else:

        prepare_region(args.region, config)


if __name__ == "__main__":
    main()
