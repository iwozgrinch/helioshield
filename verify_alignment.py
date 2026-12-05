
import rasterio
import geopandas as gpd
import numpy as np
from pathlib import Path

base = Path("data/processed")

files = {
    "Landsat": base / "peenya_landsat_aligned_30m.tif",
    "Sentinel": base / "peenya_sentinel_aligned_30m.tif"
}

print("\nHELIO SHIELD - FINAL GRID VERIFICATION")
print("=" * 50)

datasets = {}

for name, path in files.items():

    with rasterio.open(path) as src:

        datasets[name] = {
            "crs": src.crs,
            "transform": src.transform,
            "width": src.width,
            "height": src.height,
            "bounds": src.bounds
        }

        print(f"\n{name}")
        print("CRS:", src.crs)
        print("Dimensions:", src.width, "x", src.height)
        print("Resolution:", src.res)
        print("Transform:", src.transform)

        for band in range(1, src.count + 1):
            data = src.read(band)
            valid = np.isfinite(data)

            print(
                f"Band {band}: "
                f"{valid.sum()} valid pixels, "
                f"{(~valid).sum()} invalid pixels"
            )

# Compare grids
landsat = datasets["Landsat"]
sentinel = datasets["Sentinel"]

print("\nGRID COMPARISON")
print("Same CRS:", landsat["crs"] == sentinel["crs"])
print("Same transform:", landsat["transform"] == sentinel["transform"])
print("Same dimensions:",
      landsat["width"] == sentinel["width"] and
      landsat["height"] == sentinel["height"])

# Check building data in projected CRS
buildings = gpd.read_file(
    "data/raw/buildings/peenya_buildings.geojson"
)

buildings = buildings.to_crs("EPSG:32643")

print("\nBUILDING DATA")
print("Building count:", len(buildings))
print("Projected CRS:", buildings.crs)
print("Total building area (m²):",
      round(buildings.geometry.area.sum(), 2))

print("\nVerification complete!")
