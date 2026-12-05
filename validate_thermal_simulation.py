
import pandas as pd
import numpy as np

FILE = "data/processed/peenya_thermal_simulation.csv"

df = pd.read_csv(FILE)

print("\nHELIO SHIELD - THERMAL MODEL VALIDATION")
print("=" * 55)

scenarios = ["conservative", "expected", "optimistic"]

# 1. Dataset checks
print("\n1. DATASET")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Missing values:", df.isnull().sum().sum())

# 2. Roof area checks
print("\n2. ROOF AREA")
print(df["estimated_roof_area_m2"].describe().round(2))

# 3. Scenario comparison
print("\n3. SCENARIO COMPARISON")

for scenario in scenarios:

    col = f"{scenario}_daily_energy_saving_kwh"

    print(f"\n{scenario.upper()}")
    print("Mean:", round(df[col].mean(), 3))
    print("Median:", round(df[col].median(), 3))
    print("Minimum:", round(df[col].min(), 3))
    print("Maximum:", round(df[col].max(), 3))
    print("Total:", round(df[col].sum(), 2))

# 4. Logical scenario ordering
print("\n4. SCENARIO ORDER CHECK")

conservative = df[
    "conservative_daily_energy_saving_kwh"
]

expected = df[
    "expected_daily_energy_saving_kwh"
]

optimistic = df[
    "optimistic_daily_energy_saving_kwh"
]

print("Conservative <= Expected:",
      bool((conservative <= expected).all()))

print("Expected <= Optimistic:",
      bool((expected <= optimistic).all()))

# 5. Extreme buildings
print("\n5. TOP 10 BUILDINGS BY EXPECTED SAVINGS")

top = df.nlargest(
    10,
    "expected_daily_energy_saving_kwh"
)

columns = [
    "building_id",
    "building_area_m2",
    "estimated_roof_area_m2",
    "expected_daily_energy_saving_kwh"
]

print(top[columns].to_string(index=False))

# 6. Correlation checks
print("\n6. CORRELATIONS")

print(
    "Roof area vs expected electricity saving:",
    round(
        df["estimated_roof_area_m2"].corr(expected),
        3
    )
)

# 7. Invalid values
print("\n7. INVALID VALUE CHECKS")

for scenario in scenarios:

    col = f"{scenario}_daily_energy_saving_kwh"

    print(
        scenario,
        "| Negative values:",
        int((df[col] < 0).sum()),
        "| Infinite values:",
        int(np.isinf(df[col]).sum())
    )

print("\nTHERMAL VALIDATION COMPLETED")
