
import argparse
import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

QUALITY_THRESHOLDS = {
    "landsat_coverage_pct": 80,
    "sentinel_coverage_pct": 80,
    "sentinel_min_valid_pixels": 4,
    "landsat_min_observations": 12,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", required=True)
    args = parser.parse_args()

    region = args.region.lower()

    input_file = (
        BASE_DIR / "data" / "processed" / region /
        f"{region}_building_indicators.csv"
    )

    output_file = (
        BASE_DIR / "data" / "processed" / region /
        f"{region}_building_quality.csv"
    )

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    df = pd.read_csv(input_file)

    required = [
        "building_id",
        "lst_coverage_pct",
        "ndvi_coverage_pct",
        "ndvi_valid_pixels",
        "mean_observation_count",
        "mean_lst_c",
        "mean_ndvi",
        "mean_ndbi",
    ]

    missing_columns = [c for c in required if c not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df["building_id"].duplicated().any():
        raise ValueError("Duplicate building IDs detected.")

    # Group 1: Landsat data quality
    df["landsat_issue"] = (
        (df["lst_coverage_pct"] < QUALITY_THRESHOLDS["landsat_coverage_pct"])
        | (
            df["mean_observation_count"]
            < QUALITY_THRESHOLDS["landsat_min_observations"]
        )
        | df["mean_lst_c"].isna()
    ).astype(int)

    # Group 2: Sentinel data quality
    df["sentinel_issue"] = (
        (
            df["ndvi_coverage_pct"]
            < QUALITY_THRESHOLDS["sentinel_coverage_pct"]
        )
        | (
            df["ndvi_valid_pixels"]
            < QUALITY_THRESHOLDS["sentinel_min_valid_pixels"]
        )
        | df["mean_ndvi"].isna()
        | df["mean_ndbi"].isna()
    ).astype(int)

    # Each data source contributes at most one quality flag.
    df["quality_flags"] = (
        df["landsat_issue"] + df["sentinel_issue"]
    )

    df["quality_class"] = df["quality_flags"].map({
        0: "High",
        1: "Moderate",
        2: "Low",
    })

    df["quality_reason"] = df.apply(
        lambda row: (
            "Both data sources flagged"
            if row["quality_flags"] == 2
            else "Landsat issue"
            if row["landsat_issue"] == 1
            else "Sentinel issue"
            if row["sentinel_issue"] == 1
            else "No quality flags"
        ),
        axis=1,
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    print("\nHELIO SHIELD - REGIONAL QUALITY ASSESSMENT")
    print("=" * 55)
    print(f"Region: {region}")
    print(f"Buildings assessed: {len(df):,}")
    print(f"Unique IDs: {df['building_id'].nunique():,}")

    print("\nQUALITY DISTRIBUTION")
    print("-" * 40)

    counts = df["quality_class"].value_counts()

    for category in ["High", "Moderate", "Low"]:
        count = counts.get(category, 0)
        percentage = count / len(df) * 100 if len(df) else 0
        print(f"{category:12} {count:8,} ({percentage:6.2f}%)")

    print("\nSOURCE-LEVEL FLAGS")
    print("-" * 40)
    print("Landsat issues:", df["landsat_issue"].sum())
    print("Sentinel issues:", df["sentinel_issue"].sum())

    print("\nQUALITY COMBINATIONS")
    print("-" * 40)
    print(
        pd.crosstab(
            df["landsat_issue"],
            df["sentinel_issue"]
        ).to_string()
    )

    print("\nTHRESHOLDS")
    print(json.dumps(QUALITY_THRESHOLDS, indent=4))

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
