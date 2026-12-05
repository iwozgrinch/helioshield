
import rasterio
import geopandas as gpd
from pathlib import Path

base = Path("data")

files = {
    "Landsat": base / "processed/peenya_landsat_lst_2025.tif",
    "Sentinel-2": base / "processed/peenya_satellite_indices_2025.tif",
    "Buildings": base / "raw/buildings/peenya_buildings.geojson"
}

print("\nHELIO SHIELD - DATASET ALIGNMENT CHECK")
print("=" * 55)

for name in ["Landsat", "Sentinel-2"]:
    path = files[name]

    with rasterio.open(path) as src:
        print(f"\n{name}")
        print("-" * 35)
        print("CRS:", src.crs)
        print("Dimensions:", src.width, "x", src.height)
        print("Resolution:", src.res)
        print("Bounds:", src.bounds)
        print("Bands:", src.count)

buildings = gpd.read_file(files["Buildings"])

print("\nBuildings")
print("-" * 35)
print("CRS:", buildings.crs)
print("Features:", len(buildings))
print("Bounds:", buildings.total_bounds)

print("\nAlignment inspection complete!")
