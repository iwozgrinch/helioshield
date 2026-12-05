
import argparse
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio

from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

CONFIG_FILE = ROOT / "config" / "regions.json"
BOUNDARY_DIR = ROOT / "data" / "raw" / "regions"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

def load_config():

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def get_region_directories(region_id):

    if region_id == "peenya":
        raw_dir = RAW_DIR / "buildings"
        processed_dir = PROCESSED_DIR
    else:
        raw_dir = RAW_DIR / region_id
        processed_dir = PROCESSED_DIR / region_id

    processed_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return raw_dir, processed_dir


# --------------------------------------------------
# AOI GRID
# --------------------------------------------------

def create_target_grid(region_id, config):

    boundary_file = (
        BOUNDARY_DIR / f"{region_id}_aoi.geojson"
    )

    if not boundary_file.exists():
        raise FileNotFoundError(
            f"AOI not found: {boundary_file}"
        )

    boundary = gpd.read_file(boundary_file)

    boundary = boundary.to_crs(config["crs"])

    minx, miny, maxx, maxy = boundary.total_bounds

    resolution = 30

    width = math.ceil((maxx - minx) / resolution)
    height = math.ceil((maxy - miny) / resolution)

    transform = from_origin(
        minx,
        maxy,
        resolution,
        resolution
    )

    return transform, width, height


# --------------------------------------------------
# RASTER ALIGNMENT
# --------------------------------------------------

def align_raster(
    input_file,
    output_file,
    target_crs,
    target_transform,
    target_width,
    target_height,
    resampling_methods
):

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input raster not found: {input_file}"
        )

    print("\nProcessing:", input_file.name)

    with rasterio.open(input_file) as src:

        print("Source CRS:", src.crs)
        print("Source dimensions:", src.width, "x", src.height)
        print("Source bands:", src.count)
        print("Source resolution:", src.res)
        print("Source NoData:", src.nodata)

        if src.crs is None:
            raise ValueError(
                f"Source raster has no CRS: {input_file}"
            )

        if src.count != len(resampling_methods):
            raise ValueError(
                f"Expected {len(resampling_methods)} bands, "
                f"but found {src.count} in {input_file.name}"
            )

        destination = np.full(
            (
                src.count,
                target_height,
                target_width
            ),
            np.nan,
            dtype=np.float32
        )

        for band_index in range(1, src.count + 1):

            method = resampling_methods[band_index - 1]

            print(
                f"Aligning band {band_index} "
                f"using {method.name}"
            )

            source_band = src.read(
                band_index
            ).astype(np.float32)

            reproject(
                source=source_band,
                destination=destination[band_index - 1],
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=target_transform,
                dst_crs=target_crs,
                dst_nodata=np.nan,
                resampling=method,
                init_dest_nodata=True
            )

        valid_counts = []

        for band_index in range(src.count):

            valid_count = int(
                np.isfinite(destination[band_index]).sum()
            )

            valid_counts.append(valid_count)

        profile = {
            "driver": "GTiff",
            "height": target_height,
            "width": target_width,
            "count": src.count,
            "dtype": "float32",
            "crs": target_crs,
            "transform": target_transform,
            "nodata": np.nan,
            "compress": "deflate"
        }

        with rasterio.open(
            output_file,
            "w",
            **profile
        ) as dst:

            dst.write(destination)

        print("Output:", output_file)
        print("Output dimensions:",
              target_width, "x", target_height)
        print("Output CRS:", target_crs)
        print("Output resolution: 30 m")

        for index, count in enumerate(valid_counts, start=1):

            percentage = (
                count / (target_width * target_height)
            ) * 100

            print(
                f"Band {index}: {count:,} valid pixels "
                f"({percentage:.2f}% of rectangular grid)"
            )

        return valid_counts


# --------------------------------------------------
# ALIGN ONE REGION
# --------------------------------------------------

def process_region(region_id, config):

    if region_id not in config["regions"]:
        raise ValueError(
            f"Unknown region: {region_id}"
        )

    print("\n" + "=" * 65)
    print("HELIO SHIELD - SATELLITE DATA ALIGNMENT")
    print("=" * 65)

    print("Region:", config["regions"][region_id]["name"])

    raw_dir, processed_dir = get_region_directories(
        region_id
    )

    # --------------------------------------------------
    # INPUT FILES
    # --------------------------------------------------

    landsat_file = (
        raw_dir / f"{region_id}_landsat_lst_2025.tif"
    )

    sentinel_file = (
        raw_dir / f"{region_id}_satellite_indices_2025.tif"
    )

    # --------------------------------------------------
    # OUTPUT FILES
    # --------------------------------------------------

    landsat_output = (
        processed_dir / f"{region_id}_landsat_aligned_30m.tif"
    )

    sentinel_output = (
        processed_dir / f"{region_id}_sentinel_aligned_30m.tif"
    )

    # --------------------------------------------------
    # COMMON GRID
    # --------------------------------------------------

    target_crs = config["crs"]

    transform, width, height = create_target_grid(
        region_id,
        config
    )

    print("\nCOMMON TARGET GRID")
    print("-" * 45)

    print("CRS:", target_crs)
    print("Resolution: 30 m")
    print("Width:", width)
    print("Height:", height)
    print("Total pixels:", width * height)

    # --------------------------------------------------
    # LANDSAT
    # --------------------------------------------------

    # Band 1 = LST: bilinear interpolation
    # Band 2 = observation count: nearest neighbour
    landsat_counts = align_raster(
        input_file=landsat_file,
        output_file=landsat_output,
        target_crs=target_crs,
        target_transform=transform,
        target_width=width,
        target_height=height,
        resampling_methods=[
            Resampling.bilinear,
            Resampling.nearest
        ]
    )

    # --------------------------------------------------
    # SENTINEL
    # --------------------------------------------------

    # Both indices are continuous measurements.
    sentinel_counts = align_raster(
        input_file=sentinel_file,
        output_file=sentinel_output,
        target_crs=target_crs,
        target_transform=transform,
        target_width=width,
        target_height=height,
        resampling_methods=[
            Resampling.bilinear,
            Resampling.bilinear
        ]
    )

    # --------------------------------------------------
    # COVERAGE CHECK
    # --------------------------------------------------

    print("\nCOVERAGE SUMMARY")
    print("-" * 45)

    print("Landsat LST valid pixels:", landsat_counts[0])
    print("Landsat observation valid pixels:", landsat_counts[1])
    print("Sentinel NDVI valid pixels:", sentinel_counts[0])
    print("Sentinel NDBI valid pixels:", sentinel_counts[1])

    print("\nALIGNMENT COMPLETE")
    print("Landsat:", landsat_output)
    print("Sentinel:", sentinel_output)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="HelioShield regional raster alignment"
    )

    parser.add_argument(
        "--region",
        required=True,
        help="peenya, whitefield, hsr_layout or electronic_city"
    )

    args = parser.parse_args()

    config = load_config()

    process_region(
        args.region,
        config
    )


if __name__ == "__main__":
    main()
