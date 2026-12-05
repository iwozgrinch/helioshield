
import geopandas as gpd

FILE = "data/raw/buildings/peenya_buildings.geojson"

print("Loading dataset...")
buildings = gpd.read_file(FILE)

print("\n--- HELIOSHIELD DATA VALIDATION ---")

print("Total features:", len(buildings))

print("\nGeometry types:")
print(buildings.geometry.geom_type.value_counts())

print("\nMissing geometries:", buildings.geometry.isna().sum())

print("Invalid geometries:", (~buildings.geometry.is_valid).sum())

print("Duplicate records:", buildings.duplicated().sum())

print("\nFootprint area statistics (m²):")
print(buildings["footprint_area_m2"].describe())

print("\nCoordinate Reference System:")
print(buildings.crs)

print("\nValidation completed!")
