
import pandas as pd
import os

INPUT_FILE = "data/processed/peenya_building_priorities.csv"
OUTPUT_FILE = "data/processed/peenya_thermal_simulation.csv"

df = pd.read_csv(INPUT_FILE)

print("\nHELIO SHIELD - REFINED COOL ROOF ENGINE")
print("=" * 55)

# Common illustrative engineering assumptions
SOLAR_IRRADIANCE = 600
OUTSIDE_HEAT_TRANSFER = 15
ROOF_U_VALUE = 2.0
ROOF_AREA_FACTOR = 0.80

scenarios = {
    "conservative": {
        "baseline_albedo": 0.30,
        "cool_roof_albedo": 0.55,
        "conditioned_roof_fraction": 0.25,
        "cooling_coincidence": 0.40,
        "cop": 3.0,
        "sunlight_hours": 6
    },
    "expected": {
        "baseline_albedo": 0.25,
        "cool_roof_albedo": 0.65,
        "conditioned_roof_fraction": 0.50,
        "cooling_coincidence": 0.60,
        "cop": 3.0,
        "sunlight_hours": 6
    },
    "optimistic": {
        "baseline_albedo": 0.20,
        "cool_roof_albedo": 0.75,
        "conditioned_roof_fraction": 0.75,
        "cooling_coincidence": 0.80,
        "cop": 3.0,
        "sunlight_hours": 6
    }
}

# Estimated roof area
df["estimated_roof_area_m2"] = (
    df["building_area_m2"] * ROOF_AREA_FACTOR
)

for name, scenario in scenarios.items():

    delta_albedo = (
        scenario["cool_roof_albedo"]
        - scenario["baseline_albedo"]
    )

    # Solar energy absorption reduction per unit area
    solar_reduction = (
        delta_albedo * SOLAR_IRRADIANCE
    )

    # Sol-air temperature reduction
    delta_sol_air = (
        solar_reduction / OUTSIDE_HEAT_TRANSFER
    )

    # Total roof heat-transfer reduction
    heat_reduction_w = (
        ROOF_U_VALUE
        * df["estimated_roof_area_m2"]
        * delta_sol_air
    )

    heat_reduction_kw = heat_reduction_w / 1000

    # Portion associated with conditioned roof area
    conditioned_heat_reduction_kw = (
        heat_reduction_kw
        * scenario["conditioned_roof_fraction"]
    )

    # Account for cooling operation coincidence
    useful_cooling_reduction_kw = (
        conditioned_heat_reduction_kw
        * scenario["cooling_coincidence"]
    )

    # Potential electrical power reduction
    electrical_saving_kw = (
        useful_cooling_reduction_kw
        / scenario["cop"]
    )

    # Potential daily electricity saving
    daily_saving_kwh = (
        electrical_saving_kw
        * scenario["sunlight_hours"]
    )

    df[f"{name}_delta_sol_air_c"] = delta_sol_air

    df[f"{name}_heat_reduction_kw"] = (
        heat_reduction_kw
    )

    df[f"{name}_conditioned_heat_reduction_kw"] = (
        conditioned_heat_reduction_kw
    )

    df[f"{name}_electrical_saving_kw"] = (
        electrical_saving_kw
    )

    df[f"{name}_daily_energy_saving_kwh"] = (
        daily_saving_kwh
    )

# Save output
os.makedirs("data/processed", exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("\nBUILDINGS SIMULATED:", len(df))

for name in scenarios:

    column = f"{name}_daily_energy_saving_kwh"

    print(f"\n{name.upper()} SCENARIO")

    print("Mean daily electricity estimate:",
          round(df[column].mean(), 3), "kWh/building")

    print("Median daily electricity estimate:",
          round(df[column].median(), 3), "kWh/building")

    print("Total daily electricity estimate:",
          round(df[column].sum(), 2), "kWh")

print("\nMODEL ASSUMPTIONS")
print("Solar irradiance:", SOLAR_IRRADIANCE, "W/m2")
print("Outside heat transfer:", OUTSIDE_HEAT_TRANSFER, "W/m2/K")
print("Roof U-value:", ROOF_U_VALUE, "W/m2/K")
print("Roof area factor:", ROOF_AREA_FACTOR)

for name, scenario in scenarios.items():
    print(
        name,
        "| Conditioned roof:",
        scenario["conditioned_roof_fraction"],
        "| Cooling coincidence:",
        scenario["cooling_coincidence"]
    )

print("\nSaved:", OUTPUT_FILE)
print("\nRefined thermal simulation completed!")
