
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

raster_path = Path("data/processed/peenya_landsat_lst_2025.tif")
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

with rasterio.open(raster_path) as src:
    lst = src.read(1)
    obs = src.read(2)

# Preserve invalid pixels
lst = np.where(np.isfinite(lst), lst, np.nan)
obs = np.where(np.isfinite(obs), obs, np.nan)

# LST map
valid_lst = lst[np.isfinite(lst)]
vmin, vmax = np.percentile(valid_lst, [2, 98])

plt.figure(figsize=(10, 8))
plt.imshow(lst, cmap="inferno", vmin=vmin, vmax=vmax)
plt.colorbar(label="Land Surface Temperature (°C)")
plt.title("HelioShield - Peenya Land Surface Temperature (2025)")
plt.axis("off")
plt.tight_layout()
plt.savefig(output_dir / "peenya_lst_map.png", dpi=300)
plt.close()

# Observation count map
plt.figure(figsize=(10, 8))
plt.imshow(obs, cmap="viridis", vmin=0, vmax=20)
plt.colorbar(label="Number of valid Landsat observations")
plt.title("HelioShield - Landsat Observation Support (2025)")
plt.axis("off")
plt.tight_layout()
plt.savefig(output_dir / "peenya_lst_observation_map.png", dpi=300)
plt.close()

print("LST map saved:", output_dir / "peenya_lst_map.png")
print("Observation map saved:", output_dir / "peenya_lst_observation_map.png")
print("Visualisation complete!")
