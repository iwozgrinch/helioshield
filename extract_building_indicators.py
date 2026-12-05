
import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from rasterio.features import geometry_mask
from rasterio.windows import from_bounds, Window


ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = ROOT / "config" / "regions.json"

REGIONS = [
    "peenya",
    "whitefield",
    "hsr_layout",
    "electronic_city"
]

LST_BUFFER = 100
OPTICAL_BUFFER = 30


# ============================================================
# CONFIGURATION AND PATHS
# ============================================================

def load_config():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def get_paths(region):

    if region == "peenya":
        return (
            ROOT / "data/raw/buildings/peenya_buildings.geojson",
            ROOT / "data/processed/peenya_landsat_aligned_30m.tif",
            ROOT / "data/processed/peenya_sentinel_aligned_30m.tif",
            ROOT / "data/processed/peenya_building_indicators.csv"
        )

    return (
        ROOT / f"data/raw/{region}/{region}_buildings.geojson",
        ROOT / f"data/processed/{region}/{region}_landsat_aligned_30m.tif",
        ROOT / f"data/processed/{region}/{region}_sentinel_aligned_30m.tif",
        ROOT / f"data/processed/{region}/{region}_building_indicators.csv"
    )


# ============================================================
# BUILDING IDENTIFIERS
# ============================================================

def get_building_ids(buildings, region):

    if "building_id" in buildings.columns:
        ids = buildings["building_id"].astype(str)

        if ids.notna().all() and ids.is_unique:
            return ids.tolist()

    if "element" in buildings.columns and "id" in buildings.columns:

        ids = (
            region + "_"
            + buildings["element"].astype(str)
            + "_"
            + buildings["id"].astype(str)
        )

        if ids.is_unique:
            return ids.tolist()

    return [
        f"{region.upper()}_B{i:06d}"
        for i in range(1, len(buildings) + 1)
    ]


# ============================================================
# RASTER WINDOW
# ============================================================

def get_window(geometry, src):

    window = from_bounds(
        *geometry.bounds,
        transform=src.transform
    )

    col_start = int(np.floor(window.col_off))
    row_start = int(np.floor(window.row_off))

    col_end = int(np.ceil(window.col_off + window.width))
    row_end = int(np.ceil(window.row_off + window.height))

    col_start = max(0, col_start)
    row_start = max(0, row_start)

    col_end = min(src.width, col_end)
    row_end = min(src.height, row_end)

    if col_start >= col_end or row_start >= row_end:
        return None

    return Window(
        col_start,
        row_start,
        col_end - col_start,
        row_end - row_start
    )


# ============================================================
# TWO-BAND EXTRACTION
# ============================================================

def extract_two_bands(src, geometry):

    window = get_window(geometry, src)

    if window is None:
        return [
            (np.nan, 0, 0),
            (np.nan, 0, 0)
        ]

    # Read both bands in one raster operation.
    data = src.read(
        indexes=[1, 2],
        window=window,
        masked=True
    )

    transform = src.window_transform(window)

    inside = geometry_mask(
        [geometry],
        out_shape=data.shape[1:],
        transform=transform,
        invert=True,
        all_touched=True
    )

    total_pixels = int(inside.sum())

    results = []

    for band_index in range(2):

        band = data[band_index]

        values = np.asarray(
            band.data,
            dtype=np.float64
        )

        valid = (
            inside
            & ~np.ma.getmaskarray(band)
            & np.isfinite(values)
        )

        selected = values[valid]

        valid_pixels = int(selected.size)

        if valid_pixels == 0:
            results.append(
                (np.nan, 0, total_pixels)
            )
        else:
            results.append(
                (
                    float(np.mean(selected)),
                    valid_pixels,
                    total_pixels
                )
            )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="HelioShield optimized building indicator extraction"
    )

    parser.add_argument(
        "--region",
        required=True,
        choices=REGIONS
    )

    args = parser.parse_args()
    region = args.region

    config = load_config()

    region_name = config["regions"][region]["name"]
    target_crs = config["crs"]

    (
        buildings_file,
        landsat_file,
        sentinel_file,
        output_file
    ) = get_paths(region)

    for path in [
        buildings_file,
        landsat_file,
        sentinel_file
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing input: {path}"
            )

    print("\n" + "=" * 65)
    print("HELIO SHIELD - OPTIMIZED BUILDING INDICATOR EXTRACTION")
    print("=" * 65)

    print("Region:", region_name)

    # --------------------------------------------------------
    # LOAD BUILDINGS
    # --------------------------------------------------------

    print("\nLoading buildings...")

    buildings = gpd.read_file(buildings_file)

    if buildings.empty or buildings.crs is None:
        raise ValueError(
            "Building dataset is empty or CRS is missing."
        )

    buildings = buildings.to_crs(target_crs)

    buildings = buildings[
        buildings.geometry.notna()
        & ~buildings.geometry.is_empty
        & buildings.geometry.is_valid
    ].copy()

    if buildings.empty:
        raise ValueError("No valid building geometries.")

    building_ids = get_building_ids(
        buildings,
        region
    )

    print("Valid buildings:", f"{len(buildings):,}")
    print("Unique IDs:", len(set(building_ids)))

    # --------------------------------------------------------
    # OPEN RASTERS
    # --------------------------------------------------------

    print("\nOpening satellite rasters...")

    with rasterio.open(landsat_file) as landsat, \
         rasterio.open(sentinel_file) as sentinel:

        if landsat.count < 2 or sentinel.count < 2:
            raise ValueError(
                "Both rasters must contain at least two bands."
            )

        if landsat.crs != sentinel.crs:
            raise ValueError("Raster CRS mismatch.")

        if landsat.transform != sentinel.transform:
            raise ValueError("Raster transform mismatch.")

        if (
            landsat.width != sentinel.width
            or landsat.height != sentinel.height
        ):
            raise ValueError("Raster dimensions mismatch.")

        if str(landsat.crs) != target_crs:
            raise ValueError("Unexpected raster CRS.")

        print("Common grid verified.")
        print("CRS:", landsat.crs)
        print(
            "Grid:",
            landsat.width,
            "x",
            landsat.height
        )

        # ----------------------------------------------------
        # EXTRACT INDICATORS
        # ----------------------------------------------------

        results = []
        total = len(buildings)

        print("\nExtracting indicators...")

        for position, (_, row) in enumerate(
            buildings.iterrows(),
            start=1
        ):

            geometry = row.geometry
            building_id = building_ids[position - 1]

            lst_buffer = geometry.buffer(LST_BUFFER)
            optical_buffer = geometry.buffer(OPTICAL_BUFFER)

            # Two-band Landsat read.
            lst_results = extract_two_bands(
                landsat,
                lst_buffer
            )

            # Two-band Sentinel read.
            optical_results = extract_two_bands(
                sentinel,
                optical_buffer
            )

            mean_lst, lst_valid, lst_total = lst_results[0]
            mean_obs, obs_valid, obs_total = lst_results[1]

            mean_ndvi, ndvi_valid, ndvi_total = optical_results[0]
            mean_ndbi, ndbi_valid, ndbi_total = optical_results[1]

            results.append({

                "building_id": building_id,

                "building_area_m2": float(geometry.area),

                "mean_lst_c": mean_lst,
                "lst_valid_pixels": lst_valid,
                "lst_total_pixels": lst_total,

                "mean_observation_count": mean_obs,
                "observation_valid_pixels": obs_valid,
                "observation_total_pixels": obs_total,

                "mean_ndvi": mean_ndvi,
                "ndvi_valid_pixels": ndvi_valid,
                "ndvi_total_pixels": ndvi_total,

                "mean_ndbi": mean_ndbi,
                "ndbi_valid_pixels": ndbi_valid,
                "ndbi_total_pixels": ndbi_total
            })

            if position % 500 == 0 or position == total:
                print(
                    f"Processed {position:,}/{total:,} "
                    f"({position / total * 100:.1f}%)"
                )

        # ----------------------------------------------------
        # DATAFRAME
        # ----------------------------------------------------

        df = pd.DataFrame(results)

        # ----------------------------------------------------
        # COVERAGE
        # ----------------------------------------------------

        coverage_pairs = [
            (
                "lst_valid_pixels",
                "lst_total_pixels",
                "lst_coverage_pct"
            ),
            (
                "observation_valid_pixels",
                "observation_total_pixels",
                "observation_coverage_pct"
            ),
            (
                "ndvi_valid_pixels",
                "ndvi_total_pixels",
                "ndvi_coverage_pct"
            ),
            (
                "ndbi_valid_pixels",
                "ndbi_total_pixels",
                "ndbi_coverage_pct"
            )
        ]

        for valid_col, total_col, output_col in coverage_pairs:

            df[output_col] = np.where(
                df[total_col] > 0,
                100.0 * df[valid_col] / df[total_col],
                np.nan
            )

        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df.to_csv(
            output_file,
            index=False
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("EXTRACTION SUMMARY")
    print("=" * 65)

    print("Buildings processed:", f"{len(df):,}")
    print("Unique building IDs:", df["building_id"].nunique())

    print("\nCOVERAGE STATISTICS")

    coverage_columns = [
        "lst_coverage_pct",
        "observation_coverage_pct",
        "ndvi_coverage_pct",
        "ndbi_coverage_pct"
    ]

    print(
        df[coverage_columns]
        .describe(
            percentiles=[
                0.1,
                0.25,
                0.5,
                0.75,
                0.9
            ]
        )
        .round(2)
    )

    print("\nMISSING INDICATORS")

    for column in [
        "mean_lst_c",
        "mean_observation_count",
        "mean_ndvi",
        "mean_ndbi"
    ]:

        print(
            column,
            ":",
            f"{df[column].isna().sum():,}"
        )

    print("\nZERO VALID PIXELS")

    for column in [
        "lst_valid_pixels",
        "observation_valid_pixels",
        "ndvi_valid_pixels",
        "ndbi_valid_pixels"
    ]:

        print(
            column,
            ":",
            f"{(df[column] == 0).sum():,}"
        )

    print("\nSaved:", output_file)

    print("\nBUILDING INDICATOR EXTRACTION COMPLETE!")
    print("=" * 65)


if __name__ == "__main__":
    main()
