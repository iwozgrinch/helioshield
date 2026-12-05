
import rasterio
import numpy as np

file_path = "data/processed/peenya_satellite_indices_2025.tif"

with rasterio.open(file_path) as src:
    print("HELIO SHIELD - RASTER DIAGNOSTICS")
    print("---------------------------------")

    for i in range(1, src.count + 1):
        data = src.read(i)

        valid = np.isfinite(data)
        valid_data = data[valid]

        print(f"\nBand {i}: {src.descriptions[i - 1]}")
        print("Total pixels:", data.size)
        print("Valid pixels:", valid.sum())
        print("Invalid pixels:", (~valid).sum())

        if valid_data.size > 0:
            print("Minimum:", valid_data.min())
            print("Maximum:", valid_data.max())
            print("Mean:", valid_data.mean())
        else:
            print("WARNING: No valid pixels found!")

