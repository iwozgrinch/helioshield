
import pandas as pd
import numpy as np

file_path = "data/processed/peenya_building_indicators.csv"

df = pd.read_csv(file_path)

print("\nHELIO SHIELD - BUILDING DATA VALIDATION")
print("=" * 50)

print("\n1. Dataset dimensions")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n2. Missing values")
print(df.isnull().sum())

print("\n3. Valid pixel coverage")

pixel_columns = [
    "lst_valid_pixels",
    "observation_valid_pixels",
    "ndvi_valid_pixels",
    "ndbi_valid_pixels"
]

for column in pixel_columns:
    print(f"\n{column}")
    print("Minimum:", df[column].min())
    print("Median:", df[column].median())
    print("Maximum:", df[column].max())

print("\n4. Observation count statistics")
print(df["mean_observation_count"].describe().round(2))

print("\n5. Duplicate building IDs")
print(df["building_id"].duplicated().sum())

print("\n6. Indicator correlations")
print(
    df[
        ["mean_lst_c", "mean_ndvi", "mean_ndbi", "building_area_m2"]
    ].corr().round(3)
)

print("\nValidation complete!")
