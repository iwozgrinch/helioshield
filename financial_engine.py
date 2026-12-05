
import pandas as pd
import numpy as np
import os

INPUT_FILE = "data/processed/peenya_thermal_simulation.csv"
OUTPUT_FILE = "data/processed/peenya_financial_analysis.csv"
SUMMARY_FILE = "outputs/financial_scenario_summary.csv"

print("\nHELIO SHIELD - FINANCIAL BENEFIT ENGINE")
print("=" * 60)

# --------------------------------------------------
# 1. CONFIGURABLE ASSUMPTIONS
# --------------------------------------------------

INSTALLATION_COST_PER_M2 = 150       # Illustrative INR/m2
ELECTRICITY_TARIFF = 8               # Illustrative INR/kWh
OPERATING_DAYS_PER_YEAR = 300
ANNUAL_MAINTENANCE_RATE = 0.02       # 2% of installation cost

# Large footprints are flagged for manual review.
LARGE_BUILDING_THRESHOLD_M2 = 5000

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "building_id",
    "building_area_m2",
    "estimated_roof_area_m2"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

print("\nBuildings loaded:", len(df))

# --------------------------------------------------
# 3. INSTALLATION COST
# --------------------------------------------------

df["estimated_installation_cost_inr"] = (
    df["estimated_roof_area_m2"]
    * INSTALLATION_COST_PER_M2
)

df["estimated_annual_maintenance_inr"] = (
    df["estimated_installation_cost_inr"]
    * ANNUAL_MAINTENANCE_RATE
)

# --------------------------------------------------
# 4. BUILDING FOOTPRINT REVIEW FLAG
# --------------------------------------------------

df["large_footprint_review"] = (
    df["building_area_m2"]
    > LARGE_BUILDING_THRESHOLD_M2
)

# --------------------------------------------------
# 5. FINANCIAL CALCULATIONS
# --------------------------------------------------

scenarios = [
    "conservative",
    "expected",
    "optimistic"
]

for scenario in scenarios:

    daily_column = (
        f"{scenario}_daily_energy_saving_kwh"
    )

    annual_energy_column = (
        f"{scenario}_annual_energy_saving_kwh"
    )

    gross_savings_column = (
        f"{scenario}_annual_gross_savings_inr"
    )

    net_savings_column = (
        f"{scenario}_annual_net_savings_inr"
    )

    payback_column = (
        f"{scenario}_simple_payback_years"
    )

    # Estimated annual electricity reduction
    df[annual_energy_column] = (
        df[daily_column]
        * OPERATING_DAYS_PER_YEAR
    )

    # Gross monetary savings
    df[gross_savings_column] = (
        df[annual_energy_column]
        * ELECTRICITY_TARIFF
    )

    # Net annual savings after estimated maintenance
    df[net_savings_column] = (
        df[gross_savings_column]
        - df["estimated_annual_maintenance_inr"]
    )

    # Simple payback period
    df[payback_column] = np.where(
        df[net_savings_column] > 0,
        (
            df["estimated_installation_cost_inr"]
            / df[net_savings_column]
        ),
        np.nan
    )

# --------------------------------------------------
# 6. SAVE BUILDING-LEVEL RESULTS
# --------------------------------------------------

os.makedirs("data/processed", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

# --------------------------------------------------
# 7. SCENARIO SUMMARY
# --------------------------------------------------

summary_rows = []

for scenario in scenarios:

    annual_energy = (
        df[f"{scenario}_annual_energy_saving_kwh"]
    )

    gross = (
        df[f"{scenario}_annual_gross_savings_inr"]
    )

    net = (
        df[f"{scenario}_annual_net_savings_inr"]
    )

    payback = (
        df[f"{scenario}_simple_payback_years"]
    )

    summary_rows.append({
        "scenario": scenario,
        "total_annual_energy_saving_kwh": annual_energy.sum(),
        "total_annual_gross_savings_inr": gross.sum(),
        "total_annual_net_savings_inr": net.sum(),
        "total_installation_cost_inr":
            df["estimated_installation_cost_inr"].sum(),
        "mean_payback_years": payback.mean(),
        "median_payback_years": payback.median(),
        "buildings_with_valid_payback": payback.notna().sum()
    })

summary = pd.DataFrame(summary_rows)

summary.to_csv(SUMMARY_FILE, index=False)

# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\nFINANCIAL ASSUMPTIONS")
print("-" * 45)
print("Installation cost:", INSTALLATION_COST_PER_M2, "INR/m2")
print("Electricity tariff:", ELECTRICITY_TARIFF, "INR/kWh")
print("Operating days:", OPERATING_DAYS_PER_YEAR)
print("Annual maintenance:", ANNUAL_MAINTENANCE_RATE * 100, "%")

print("\nTOTAL ESTIMATED INSTALLATION COST")
print(
    f"Rs. {df['estimated_installation_cost_inr'].sum():,.2f}"
)

print("\nSCENARIO FINANCIAL SUMMARY")
print("-" * 60)

for _, row in summary.iterrows():

    print(f"\n{row['scenario'].upper()}")

    print(
        "Annual electricity estimate:",
        f"{row['total_annual_energy_saving_kwh']:,.2f} kWh"
    )

    print(
        "Annual gross savings:",
        f"Rs. {row['total_annual_gross_savings_inr']:,.2f}"
    )

    print(
        "Annual net savings:",
        f"Rs. {row['total_annual_net_savings_inr']:,.2f}"
    )

    print(
        "Mean simple payback:",
        f"{row['mean_payback_years']:.2f} years"
    )

    print(
        "Median simple payback:",
        f"{row['median_payback_years']:.2f} years"
    )

# --------------------------------------------------
# 9. LARGE FOOTPRINT REVIEW
# --------------------------------------------------

large_count = int(df["large_footprint_review"].sum())

print("\nLARGE FOOTPRINT REVIEW")
print("Buildings flagged:", large_count)

print("\nTOP 10 BUILDINGS BY EXPECTED ANNUAL NET SAVINGS")

top = df.nlargest(
    10,
    "expected_annual_net_savings_inr"
)

columns = [
    "building_id",
    "building_area_m2",
    "expected_annual_energy_saving_kwh",
    "expected_annual_net_savings_inr",
    "expected_simple_payback_years",
    "large_footprint_review"
]

print(top[columns].to_string(index=False))

print("\nFILES SAVED")
print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\nFINANCIAL ENGINE COMPLETED!")
print("Note: All financial outputs are illustrative estimates.")
