
import pandas as pd

INPUT_FILE = "data/processed/peenya_building_priorities.csv"

df = pd.read_csv(INPUT_FILE)

print("\nHELIO SHIELD - PRIORITY DIAGNOSTICS")
print("=" * 55)

# 1. Check priority against data quality
print("\n1. Priority category vs data quality")
print(
    pd.crosstab(
        df["priority_category"],
        df["data_quality"],
        margins=True
    )
)

# 2. Check component score distributions
components = [
    "thermal_score",
    "vegetation_score",
    "builtup_score",
    "priority_score"
]

print("\n2. Score component statistics")
print(df[components].describe().round(2))

# 3. Check correlations
print("\n3. Score correlations")
print(
    df[
        [
            "thermal_score",
            "vegetation_score",
            "builtup_score",
            "priority_score"
        ]
    ].corr().round(3)
)

# 4. Inspect the highest-priority buildings
print("\n4. Top 20 priority buildings with quality")
print(
    df[
        [
            "building_id",
            "data_quality",
            "thermal_score",
            "vegetation_score",
            "builtup_score",
            "priority_score"
        ]
    ].head(20).to_string(index=False)
)

# 5. Check buildings with weaker data quality
print("\n5. Buildings with Moderate or Low data quality")
print(
    df[df["data_quality"] != "High"][
        [
            "building_id",
            "data_quality",
            "priority_score",
            "priority_category"
        ]
    ].head(20).to_string(index=False)
)

print("\nDiagnostics complete!")
