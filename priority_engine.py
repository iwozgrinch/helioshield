
import argparse
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

THERMAL_WEIGHT = 0.50
VEGETATION_WEIGHT = 0.30
BUILTUP_WEIGHT = 0.20

THRESHOLDS = {
    "Very High": 70,
    "High": 50,
    "Moderate": 30,
}


def normalize(series):
    minimum = series.min()
    maximum = series.max()

    if maximum == minimum:
        return pd.Series(0.0, index=series.index)

    return (series - minimum) / (maximum - minimum)


def classify_priority(score):
    if pd.isna(score):
        return "Not assessed"
    elif score >= THRESHOLDS["Very High"]:
        return "Very High"
    elif score >= THRESHOLDS["High"]:
        return "High"
    elif score >= THRESHOLDS["Moderate"]:
        return "Moderate"
    else:
        return "Low"


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--region", required=True)
    args = parser.parse_args()

    region = args.region.lower()

    # Preserve the original Peenya file locations.
    if region == "peenya":
        folder = BASE_DIR / "data" / "processed"
    else:
        folder = BASE_DIR / "data" / "processed" / region

    input_file = folder / f"{region}_building_quality.csv"
    output_file = folder / f"{region}_building_priorities.csv"

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    df = pd.read_csv(input_file)

    print("\nHELIO SHIELD - REGIONAL BUILDING PRIORITY ENGINE")
    print("=" * 60)
    print("Region:", region)
    print("Buildings loaded:", f"{len(df):,}")

    required = [
        "building_id",
        "mean_lst_c",
        "mean_ndvi",
        "mean_ndbi",
        "quality_class",
    ]

    missing_columns = [
        col for col in required if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df["building_id"].duplicated().any():
        raise ValueError("Duplicate building IDs detected.")

    # Only buildings with all three indicators can be scored.
    indicators = [
        "mean_lst_c",
        "mean_ndvi",
        "mean_ndbi",
    ]

    for col in indicators:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid_mask = (
        df[indicators].notna().all(axis=1)
        & df[indicators].apply(
            lambda col: col.map(
                lambda value: pd.notna(value) and abs(value) != float("inf")
            )
        ).all(axis=1)
    )

    valid = df.loc[valid_mask].copy()

    print("Buildings eligible for scoring:", f"{len(valid):,}")
    print("Buildings not assessed:", f"{(~valid_mask).sum():,}")

    # Initialize scores as missing.
    score_columns = [
        "thermal_score",
        "vegetation_score",
        "builtup_score",
        "priority_score",
    ]

    for col in score_columns:
        df[col] = float("nan")

    # Thermal priority: higher LST = higher priority.
    valid["thermal_score"] = (
        normalize(valid["mean_lst_c"]) * 100
    )

    # Vegetation priority: lower NDVI = higher priority.
    valid["vegetation_score"] = (
        1 - normalize(valid["mean_ndvi"])
    ) * 100

    # Built-up priority: higher NDBI = higher priority.
    valid["builtup_score"] = (
        normalize(valid["mean_ndbi"]) * 100
    )

    # Weighted combined priority.
    valid["priority_score"] = (
        valid["thermal_score"] * THERMAL_WEIGHT
        + valid["vegetation_score"] * VEGETATION_WEIGHT
        + valid["builtup_score"] * BUILTUP_WEIGHT
    )

    # Transfer calculated scores to original dataset.
    df.loc[valid.index, score_columns] = (
        valid[score_columns]
    )

    df["priority_category"] = (
        df["priority_score"].apply(classify_priority)
    )

    # Preserve quality class as a separate confidence attribute.
    df["data_confidence"] = df["quality_class"]

    # Sort assessed buildings first.
    df["_sort_score"] = df["priority_score"].fillna(-1)

    df = df.sort_values(
        "_sort_score",
        ascending=False
    ).drop(columns="_sort_score")

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_file, index=False)

    print("\nPRIORITY CATEGORY DISTRIBUTION")
    print("-" * 45)
    print(df["priority_category"].value_counts().to_string())

    print("\nDATA CONFIDENCE DISTRIBUTION")
    print("-" * 45)
    print(df["data_confidence"].value_counts().to_string())

    print("\nPRIORITY SCORE STATISTICS")
    print("-" * 45)
    print(df["priority_score"].describe().round(2).to_string())

    print("\nTOP 10 PRIORITY BUILDINGS")
    print("-" * 80)

    display_columns = [
        "building_id",
        "mean_lst_c",
        "mean_ndvi",
        "mean_ndbi",
        "quality_class",
        "priority_score",
        "priority_category",
    ]

    print(
        df.loc[df["priority_score"].notna(), display_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nSaved:", output_file)
    print("\nPriority engine completed successfully!")


if __name__ == "__main__":
    main()
