
import pandas as pd
import os

INPUT_FILE = "data/processed/peenya_financial_analysis.csv"

OUTPUT_FILE = "data/processed/peenya_carbon_analysis.csv"

SUMMARY_FILE = "outputs/carbon_scenario_summary.csv"

# CEA national weighted-average grid emission factor
GRID_EMISSION_FACTOR = 0.675  # kg CO2 per kWh

EMISSION_FACTOR_SOURCE = (
    "CEA CO2 Baseline Database Version 22.0"
)

EMISSION_FACTOR_YEAR = "FY 2025-26"

SCENARIOS = [
    "conservative",
    "expected",
    "optimistic"
]

print("\nHELIO SHIELD - CARBON BENEFIT ENGINE")
print("=" * 60)

# --------------------------------------------------
# 1. LOAD FINANCIAL DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("\nBuildings loaded:", len(df))

# --------------------------------------------------
# 2. CALCULATE BUILDING-LEVEL EMISSIONS
# --------------------------------------------------

for scenario in SCENARIOS:

    energy_column = (
        f"{scenario}_annual_energy_saving_kwh"
    )

    carbon_kg_column = (
        f"{scenario}_avoided_co2_kg_per_year"
    )

    carbon_tonnes_column = (
        f"{scenario}_avoided_co2_tonnes_per_year"
    )

    if energy_column not in df.columns:
        raise ValueError(
            f"Missing required column: {energy_column}"
        )

    # Estimated avoided CO2 in kilograms
    df[carbon_kg_column] = (
        df[energy_column]
        * GRID_EMISSION_FACTOR
    )

    # Convert kilograms into tonnes
    df[carbon_tonnes_column] = (
        df[carbon_kg_column] / 1000
    )

# --------------------------------------------------
# 3. SAVE BUILDING-LEVEL RESULTS
# --------------------------------------------------

os.makedirs("data/processed", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

# --------------------------------------------------
# 4. SCENARIO SUMMARY
# --------------------------------------------------

summary_rows = []

for scenario in SCENARIOS:

    energy_column = (
        f"{scenario}_annual_energy_saving_kwh"
    )

    carbon_kg_column = (
        f"{scenario}_avoided_co2_kg_per_year"
    )

    carbon_tonnes_column = (
        f"{scenario}_avoided_co2_tonnes_per_year"
    )

    summary_rows.append({

        "scenario": scenario,

        "annual_energy_saving_kwh":
            df[energy_column].sum(),

        "annual_avoided_co2_kg":
            df[carbon_kg_column].sum(),

        "annual_avoided_co2_tonnes":
            df[carbon_tonnes_column].sum(),

        "mean_avoided_co2_kg_per_building":
            df[carbon_kg_column].mean(),

        "median_avoided_co2_kg_per_building":
            df[carbon_kg_column].median()

    })

summary = pd.DataFrame(summary_rows)

summary.to_csv(SUMMARY_FILE, index=False)

# --------------------------------------------------
# 5. DISPLAY RESULTS
# --------------------------------------------------

print("\nEMISSION FACTOR")
print("-" * 45)

print("Factor:", GRID_EMISSION_FACTOR, "kg CO2/kWh")
print("Source:", EMISSION_FACTOR_SOURCE)
print("Reference year:", EMISSION_FACTOR_YEAR)

print("\nANNUAL CARBON BENEFITS")
print("-" * 60)

for _, row in summary.iterrows():

    print(f"\n{row['scenario'].upper()}")

    print(
        "Annual electricity estimate:",
        f"{row['annual_energy_saving_kwh']:,.2f} kWh"
    )

    print(
        "Avoided CO2:",
        f"{row['annual_avoided_co2_kg']:,.2f} kg"
    )

    print(
        "Avoided CO2:",
        f"{row['annual_avoided_co2_tonnes']:,.2f} tonnes"
    )

    print(
        "Mean per building:",
        f"{row['mean_avoided_co2_kg_per_building']:.2f} kg/year"
    )

# --------------------------------------------------
# 6. TOP 10 BUILDINGS
# --------------------------------------------------

print("\nTOP 10 BUILDINGS BY EXPECTED CARBON BENEFIT")

top = df.nlargest(
    10,
    "expected_avoided_co2_tonnes_per_year"
)

columns = [
    "building_id",
    "building_area_m2",
    "expected_annual_energy_saving_kwh",
    "expected_avoided_co2_tonnes_per_year"
]

print(top[columns].to_string(index=False))

# --------------------------------------------------
# 7. SAVE SUMMARY
# --------------------------------------------------

print("\nFILES SAVED")
print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\nCARBON ENGINE COMPLETED!")

print(
    "\nNote: Avoided emissions are model-based estimates, "
    "not measured reductions."
)
