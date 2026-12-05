
import argparse
import json
from pathlib import Path

import ee


# ==================================================
# HELIO SHIELD - REGIONAL LAND SURFACE TEMPERATURE
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

CONFIG_FILE = ROOT / "config" / "regions.json"
BOUNDARY_DIR = ROOT / "data" / "raw" / "regions"

EE_PROJECT = "helioshield"
DRIVE_FOLDER = "HelioShield"
NODATA_VALUE = -9999


# ==================================================
# EARTH ENGINE INITIALIZATION
# ==================================================

def initialize_earth_engine():

    try:
        ee.Initialize(project=EE_PROJECT)

    except Exception:
        print("Earth Engine authentication required...")
        ee.Authenticate()
        ee.Initialize(project=EE_PROJECT)

    print("Earth Engine initialized successfully.")


# ==================================================
# LOAD CONFIGURATION
# ==================================================

def load_config():

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Configuration not found: {CONFIG_FILE}"
        )

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# ==================================================
# LOAD REGION GEOMETRY
# ==================================================

def load_region_geometry(region_id):

    boundary_file = (
        BOUNDARY_DIR / f"{region_id}_aoi.geojson"
    )

    if not boundary_file.exists():
        raise FileNotFoundError(
            f"AOI not found: {boundary_file}\n"
            "Run region_manager.py first."
        )

    with open(boundary_file, "r", encoding="utf-8") as file:
        geojson = json.load(file)

    return ee.Geometry(
        geojson["features"][0]["geometry"]
    )


# ==================================================
# LANDSAT CLOUD AND QUALITY MASK
# ==================================================

def mask_landsat(image):

    qa_pixel = image.select("QA_PIXEL")
    qa_radsat = image.select("QA_RADSAT")

    # Mask:
    # Bit 0: Fill
    # Bit 1: Dilated cloud
    # Bit 2: Cirrus
    # Bit 3: Cloud
    # Bit 4: Cloud shadow
    # Bit 5: Snow

    clear_mask = qa_pixel.bitwiseAnd(63).eq(0)

    # Remove saturated pixels.
    saturation_mask = qa_radsat.eq(0)

    return image.updateMask(
        clear_mask.And(saturation_mask)
    )


# ==================================================
# LAND SURFACE TEMPERATURE CALCULATION
# ==================================================

def calculate_lst(image):

    lst = (
        image.select("ST_B10")
        .multiply(0.00341802)
        .add(149.0)
        .subtract(273.15)
        .rename("lst_c")
    )

    return lst.copyProperties(
        image,
        [
            "system:time_start",
            "CLOUD_COVER"
        ]
    )


# ==================================================
# LOAD LANDSAT COLLECTION
# ==================================================

def load_landsat_collection(
    collection_id,
    aoi,
    start_date,
    end_date
):

    collection = (
        ee.ImageCollection(collection_id)
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(
            ee.Filter.eq(
                "PROCESSING_LEVEL",
                "L2SP"
            )
        )
        .filter(
            ee.Filter.lt(
                "CLOUD_COVER",
                40
            )
        )
        .map(mask_landsat)
        .map(calculate_lst)
    )

    return collection


# ==================================================
# PROCESS REGION
# ==================================================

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
    print("HELIO SHIELD - LAND SURFACE TEMPERATURE")
    print("=" * 65)

    print("Region:", region["name"])
    print("Start date:", start_date)
    print("End date (exclusive):", end_date)

    # --------------------------------------------------
    # LOAD LANDSAT 8
    # --------------------------------------------------

    print("\nLoading Landsat 8...")

    landsat8 = load_landsat_collection(
        "LANDSAT/LC08/C02/T1_L2",
        aoi,
        start_date,
        end_date
    )

    # --------------------------------------------------
    # LOAD LANDSAT 9
    # --------------------------------------------------

    print("Loading Landsat 9...")

    landsat9 = load_landsat_collection(
        "LANDSAT/LC09/C02/T1_L2",
        aoi,
        start_date,
        end_date
    )

    # --------------------------------------------------
    # MERGE COLLECTIONS
    # --------------------------------------------------

    combined = landsat8.merge(landsat9)

    count_l8 = landsat8.size().getInfo()
    count_l9 = landsat9.size().getInfo()
    total_count = combined.size().getInfo()

    print("\nIMAGE COLLECTION SUMMARY")
    print("-" * 45)

    print("Landsat 8 images:", count_l8)
    print("Landsat 9 images:", count_l9)
    print("Combined images:", total_count)

    if total_count == 0:
        raise ValueError(
            f"No Landsat images found for {region_id}."
        )

    # --------------------------------------------------
    # MEDIAN LST COMPOSITE
    # --------------------------------------------------

    lst_composite = (
        combined.median()
        .rename("lst_c")
        .clip(aoi)
    )

    # --------------------------------------------------
    # OBSERVATION COUNT
    # --------------------------------------------------

    observation_count = (
        combined.count()
        .rename("observation_count")
        .clip(aoi)
    )

    # --------------------------------------------------
    # COMBINE OUTPUT BANDS
    # --------------------------------------------------

    export_image = (
        lst_composite
        .addBands(observation_count)
        .toFloat()
    )

    # --------------------------------------------------
    # STATISTICS
    # --------------------------------------------------

    statistics = lst_composite.reduceRegion(
        reducer=(
            ee.Reducer.mean()
            .combine(
                reducer2=ee.Reducer.minMax(),
                sharedInputs=True
            )
        ),
        geometry=aoi,
        scale=100,
        maxPixels=1e13,
        tileScale=4
    ).getInfo()

    print("\nLST STATISTICS")
    print("-" * 45)

    print(
        "Mean LST:",
        statistics.get("lst_c_mean")
    )

    print(
        "Minimum LST:",
        statistics.get("lst_c_min")
    )

    print(
        "Maximum LST:",
        statistics.get("lst_c_max")
    )

    # --------------------------------------------------
    # EXPORT TO GOOGLE DRIVE
    # --------------------------------------------------

    export_description = (
        f"{region_id}_landsat_lst_2025"
    )

    task = ee.batch.Export.image.toDrive(
        image=export_image,
        description=export_description,
        folder=DRIVE_FOLDER,
        fileNamePrefix=export_description,
        region=aoi,
        scale=30,
        crs=config["crs"],
        maxPixels=1e13,
        fileFormat="GeoTIFF",
        formatOptions={
            "noData": NODATA_VALUE
        }
    )

    task.start()

    print("\nEXPORT SUBMITTED")
    print("-" * 45)

    print("Task ID:", task.id)
    print("Drive folder:", DRIVE_FOLDER)
    print("File prefix:", export_description)

    print("Band 1: lst_c")
    print("Band 2: observation_count")

    print("NoData value:", NODATA_VALUE)

    print("\nMonitor the task in Earth Engine Tasks.")

    print("\nLANDSAT PROCESSING SUBMITTED SUCCESSFULLY")


# ==================================================
# MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="HelioShield regional Landsat LST engine"
    )

    parser.add_argument(
        "--region",
        required=True,
        choices=[
            "peenya",
            "whitefield",
            "hsr_layout",
            "electronic_city"
        ],
        help="Select study region"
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
