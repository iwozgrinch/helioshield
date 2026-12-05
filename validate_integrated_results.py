
import pandas as pd
import numpy as np

THERMAL_FILE = "data/processed/peenya_thermal_simulation.csv"
FINANCIAL_FILE = "data/processed/peenya_financial_analysis.csv"
CARBON_FILE = "data/processed/peenya_carbon_analysis.csv"

EMISSION_FACTOR = 0.675
TOLERANCE = 1e-6

SCENARIOS = ["conservative", "expected", "optimistic"]

print("\nHELIO SHIELD - INTEGRATED VALIDATION")
print("=" * 60)

thermal = pd.read_csv(THERMAL_FILE)
financial = pd.read_csv(FINANCIAL_FILE)
carbon = pd.read_csv(CARBON_FILE)

# --------------------------------------------------
# 1. DATASET CONSISTENCY
# --------------------------------------------------

print("\n1. DATASET CONSISTENCY")

datasets = {
    "Thermal": thermal,
    "Financial": financial,
    "Carbon": carbon
}

for name, data in datasets.items():
    print(
        name,
        "| Rows:", len(data),
        "| Unique IDs:", data["building_id"].nunique(),
        "| Missing values:", data.isnull().sum().sum()
    )

ids_match = (
    set(thermal["building_id"])
    == set(financial["building_id"])
    == set(carbon["building_id"])
)

print("Building IDs match:", ids_match)

# --------------------------------------------------
# 2. ELECTRICITY CONSISTENCY
# --------------------------------------------------

print("\n2. ELECTRICITY CONSISTENCY")

for scenario in SCENARIOS:

    column = f"{scenario}_annual_energy_saving_kwh"

    difference = (
        financial[column].sum()
        - carbon[column].sum()
    )

    print(
        scenario,
        "| Financial vs Carbon difference:",
        round(difference, 8), "kWh"
    )

# --------------------------------------------------
# 3. FINANCIAL FORMULA CHECK
# --------------------------------------------------

print("\n3. FINANCIAL FORMULA CHECK")

for scenario in SCENARIOS:

    energy = financial[
        f"{scenario}_annual_energy_saving_kwh"
    ]

    gross = financial[
        f"{scenario}_annual_gross_savings_inr"
    ]

    expected_gross = energy * 8

    max_error = (
        gross - expected_gross
    ).abs().max()

    print(
        scenario,
        "| Maximum gross savings error:",
        round(max_error, 8), "INR"
    )

# --------------------------------------------------
# 4. CARBON FORMULA CHECK
# --------------------------------------------------

print("\n4. CARBON FORMULA CHECK")

for scenario in SCENARIOS:

    energy = carbon[
        f"{scenario}_annual_energy_saving_kwh"
    ]

    actual = carbon[
        f"{scenario}_avoided_co2_tonnes_per_year"
    ]

    expected = energy * EMISSION_FACTOR / 1000

    max_error = (
        actual - expected
    ).abs().max()

    print(
        scenario,
        "| Maximum carbon calculation error:",
        round(max_error, 10), "tonnes"
    )

# --------------------------------------------------
# 5. SCENARIO ORDER
# --------------------------------------------------

print("\n5. SCENARIO ORDER")

for prefix, data in [
    ("Daily energy", thermal),
    ("Annual energy", financial),
    ("Carbon", carbon)
]:

    columns = [
        f"{scenario}_"
        + (
            "daily_energy_saving_kwh"
            if prefix == "Daily energy"
            else (
                "annual_energy_saving_kwh"
                if prefix == "Annual energy"
                else "avoided_co2_tonnes_per_year"
            )
        )
        for scenario in SCENARIOS
    ]

    ordered = (
        (data[columns[0]] <= data[columns[1]]).all()
        and
        (data[columns[1]] <= data[columns[2]]).all()
    )

    print(prefix, "| Ordered correctly:", ordered)

# --------------------------------------------------
# 6. DATA QUALITY FLAGS
# --------------------------------------------------

print("\n6. LARGE FOOTPRINT REVIEW")

if "large_footprint_review" in financial.columns:
    print(
        "Flagged buildings:",
        int(financial["large_footprint_review"].sum())
    )

# --------------------------------------------------
# 7. FINAL CHECKS
# --------------------------------------------------

checks = {
    "Same building IDs": ids_match,
    "Thermal row count": len(thermal) == 1698,
    "Financial row count": len(financial) == 1698,
    "Carbon row count": len(carbon) == 1698,
    "No duplicate thermal IDs":
        thermal["building_id"].is_unique,
    "No duplicate financial IDs":
        financial["building_id"].is_unique,
    "No duplicate carbon IDs":
        carbon["building_id"].is_unique
}

print("\n7. FINAL VALIDATION")
print("-" * 50)

for name, passed in checks.items():
    print(name, ":", "PASS" if passed else "FAIL")

print(
    "\nOverall result:",
    "PASS" if all(checks.values()) else "REVIEW REQUIRED"
)

print("\nINTEGRATED VALIDATION COMPLETED")
