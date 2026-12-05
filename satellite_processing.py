
import ee

ee.Initialize(project="helioshield")

# 1. Define the approximate Peenya study area
peenya = ee.Geometry.Point([77.5199, 13.0285]).buffer(5000)

# 2. Load Sentinel-2 imagery
collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(peenya)
    .filterDate("2025-01-01", "2025-12-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
)

# 3. Mask clouds, shadows and snow using the SCL band
def mask_clouds(image):
    scl = image.select("SCL")

    clear = (
        scl.eq(4)
        .Or(scl.eq(5))
        .Or(scl.eq(6))
        .Or(scl.eq(7))
    )

    return image.updateMask(clear)

# 4. Create a cloud-masked median composite
composite = collection.map(mask_clouds).median()

# 5. Calculate NDVI
ndvi = composite.normalizedDifference(["B8", "B4"]).rename("NDVI")

# 6. Calculate NDBI
ndbi = composite.normalizedDifference(["B11", "B8"]).rename("NDBI")

# 7. Combine both indices
indices = ndvi.addBands(ndbi)

# 8. Calculate average values over the study area
statistics = indices.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=peenya,
    scale=20,
    maxPixels=1e9
)

# 9. Display results
results = statistics.getInfo()

print("HELIO SHIELD - SATELLITE ANALYSIS")
print("---------------------------------")
print("Study area: Peenya, Bengaluru")
print("Dataset: Sentinel-2 SR Harmonized")
print("Composite: Cloud-masked median")
print("Analysis resolution: 20 metres")
print("Mean NDVI:", results.get("NDVI"))
print("Mean NDBI:", results.get("NDBI"))
