
import rasterio
import numpy as np
from pathlib import Path

raster_path = Path("data/processed/peenya_landsat_lst_2025.tif")

with rasterio.open(raster_path) as src:
    print("LANDSAT LST RASTER INSPECTION")
    print("-" * 40)

    print("CRS:", src.crs)
    print("Dimensions:", src.width, "x", src.height)
    print("Bands:", src.count)
    print("Data types:", src.dtypes)
    print("NoData:", src.nodata)
    print("Band descriptions:", src.descriptions)
    print("Resolution:", src.res)

    for band_number in range(1, src.count + 1):
        data = src.read(band_number)
        valid = data[np.isfinite(data)]

        print(f"\nBand {band_number}")
        print("Valid pixels:", len(valid))
        print("Invalid pixels:", np.size(data) - len(valid))

        if len(valid) > 0:
            print("Minimum:", np.min(valid))
            print("Maximum:", np.max(valid))
            print("Mean:", np.mean(valid))
