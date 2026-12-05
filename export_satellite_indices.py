
import argparse
import json
from pathlib import Path

import ee


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

CONFIG_FILE = ROOT / "config" / "regions.json"
BOUNDARY_DIR = ROOT / "data" / "raw" / "regions"

EE_PROJECT = "helioshield"
DRIVE_FOLDER = "HelioShield"


# --------------------------------------------------
# EARTH ENGINE INITIALIZATION
# --------------------------------------------------

def initialize_earth_engine():

    try:
        ee.Initialize(project=EE_PROJECT)

    except Exception:
        print("Earth Engine authentication required...")
        ee.Authenticate()
        ee.Initialize(project=EE_PROJECT)

    print("Earth Engine initialized successfully.")


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

def load_config():

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def load_region_geometry(region_id):

    boundary_file = (
        BOUNDARY_DIR / f"{region_id}_aoi.geojson"
    )

    if not boundary_file.exists():
        raise FileNotFoundError(
            f"AOI not found: {boundary_file}"
        )

    with open(boundary_file, "r", encoding="utf-8") as file:
        geojson = json.load(file)

    return ee.Geometry(
        geojson["features"][0]["geometry"]
    )


# --------------------------------------------------
# SENTINEL-2 CLOUD MASK
# --------------------------------------------------

def mask_sentinel2(image):

    scl = image.select("SCL")

    # Retain:
    # 4 = Vegetation
    # 5 = Bare soil
    # 6 = Water
    # 7 = Unclassified
    valid_mask = (
        scl.eq(4)
        .Or(scl.eq(5))
        .Or(scl.eq(6))
        .Or(scl.eq(7))
    )

    return image.updateMask(valid_mask)


# --------------------------------------------------
# CALCULATE NDVI AND NDBI
# --------------------------------------------------

def calculate_indices(image):

    ndvi = (
        image.normalizedDifference(["B8", "B4"])
        .rename("ndvi")
    )

    ndbi = (
        image.normalizedDifference(["B11", "B8"])
        .rename("ndbi")
    )

    return (
        ndvi.addBands(ndbi)
        .copyProperties(
            image,
            ["system:time_start", "CLOUDY_PIXEL_PERCENTAGE"]
        )
    )


# --------------------------------------------------
# PROCESS REGION
# --------------------------------------------------

def process_region(region_id, config):

    if region_id not in config["regions"]:
        raise ValueError(
            f"Unknown region: {region_id}"
        )

    region = config["regions"][region_id]

    start_date = config["data_start"]
    end_date = config["data_end"]

    aoi = load_region_geometry(region_id)

    print("\n" + "=" * 65)
    print("HELIO SHIELD - SENTINEL-2 SATELLITE INDICES")
    print("=" * 65)

    print("Region:", region["name"])
    print("Start date:", start_date)
    print("End date (exclusive):", end_date)

    # --------------------------------------------------
    # LOAD COLLECTION
    # --------------------------------------------------

    collection = (
        ee.ImageCollection(
            "COPERNICUS/S2_SR_HARMONIZED"
        )
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(
            ee.Filter.lt(
                "CLOUDY_PIXEL_PERCENTAGE",
                30
            )
        )
        .map(mask_sentinel2)
        .map(calculate_indices)
    )

    image_count = collection.size().getInfo()

    print("\nSentinel-2 images:", image_count)

    if image_count == 0:
        raise ValueError(
            f"No Sentinel-2 images found for {region_id}."
        )

    # --------------------------------------------------
    # MEDIAN COMPOSITE
    # --------------------------------------------------

    composite = collection.median().clip(aoi)

    ndvi = composite.select("ndvi")
    ndbi = composite.select("ndbi")

    # --------------------------------------------------
    # STATISTICS
    # --------------------------------------------------

    statistics = composite.reduceRegion(
        reducer=ee.Reducer.mean()
        .combine(
            reducer2=ee.Reducer.minMax(),
            sharedInputs=True
        ),
        geometry=aoi,
        scale=20,
        maxPixels=1e13,
        tileScale=4
    ).getInfo()

    print("\nINDEX STATISTICS")
    print("-" * 45)

    print("Mean NDVI:", statistics.get("ndvi_mean"))
    print("Minimum NDVI:", statistics.get("ndvi_min"))
    print("Maximum NDVI:", statistics.get("ndvi_max"))

    print("Mean NDBI:", statistics.get("ndbi_mean"))
    print("Minimum NDBI:", statistics.get("ndbi_min"))
    print("Maximum NDBI:", statistics.get("ndbi_max"))

    # --------------------------------------------------
    # EXPORT
    # --------------------------------------------------

    export_description = (
        f"{region_id}_satellite_indices_2025"
    )

    task = ee.batch.Export.image.toDrive(
        image=composite.toFloat(),
        description=export_description,
        folder=DRIVE_FOLDER,
        fileNamePrefix=export_description,
        region=aoi,
        scale=20,
        crs=config["crs"],
        maxPixels=1e13,
        fileFormat="GeoTIFF"
    )

    task.start()

    print("\nEXPORT SUBMITTED")
    print("Task ID:", task.id)
    print("Drive folder:", DRIVE_FOLDER)
    print("File prefix:", export_description)
    print("Bands: ndvi, ndbi")

    print("\nMonitor the task in Earth Engine Tasks.")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="HelioShield Sentinel-2 index engine"
    )

    parser.add_argument(
        "--region",
        required=True,
        help="peenya, whitefield, hsr_layout or electronic_city"
    )

    args = parser.parse_args()

    config = load_config()

    initialize_earth_engine()

    process_region(
        args.region,
        config
    )


if __name__ == "__main__":
    main()
