
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import os

file_path = "data/processed/peenya_satellite_indices_2025.tif"
output_dir = "outputs"

os.makedirs(output_dir, exist_ok=True)

with rasterio.open(file_path) as src:
    ndvi = src.read(1).astype(float)
    ndbi = src.read(2).astype(float)
    bounds = src.bounds

# Convert invalid pixels to NaN
ndvi[~np.isfinite(ndvi)] = np.nan
ndbi[~np.isfinite(ndbi)] = np.nan

extent = [
    bounds.left,
    bounds.right,
    bounds.bottom,
    bounds.top
]

# NDVI map
plt.figure(figsize=(10, 8))
plt.imshow(
    ndvi,
    cmap="YlGn",
    vmin=-1,
    vmax=1,
    extent=extent,
    origin="upper"
)
plt.colorbar(label="NDVI")
plt.title("HelioShield - Vegetation Distribution (NDVI)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()
plt.savefig(
    os.path.join(output_dir, "peenya_ndvi_map.png"),
    dpi=300
)
plt.close()

# NDBI map
plt.figure(figsize=(10, 8))
plt.imshow(
    ndbi,
    cmap="RdYlBu_r",
    vmin=-1,
    vmax=1,
    extent=extent,
    origin="upper"
)
plt.colorbar(label="NDBI")
plt.title("HelioShield - Built-up Surface Indicator (NDBI)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()
plt.savefig(
    os.path.join(output_dir, "peenya_ndbi_map.png"),
    dpi=300
)
plt.close()

print("Satellite maps generated successfully!")
print("Saved:")
print("outputs/peenya_ndvi_map.png")
print("outputs/peenya_ndbi_map.png")
