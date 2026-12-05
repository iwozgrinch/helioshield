
import ee

ee.Initialize(project="helioshield")

# Approximate centre of Peenya Industrial Area
peenya = ee.Geometry.Point([77.5199, 13.0285]).buffer(5000)

# Load Sentinel-2 Surface Reflectance imagery
collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(peenya)
    .filterDate("2025-01-01", "2025-12-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
)

# Retrieve basic information
image_count = collection.size().getInfo()

print("HelioShield - Earth Engine Test")
print("--------------------------------")
print("Study area: Peenya, Bengaluru")
print("Dataset: Sentinel-2 SR Harmonized")
print("Period: January-November 2025")
print("Available satellite images:", image_count)

if image_count > 0:
    image = ee.Image(collection.sort("CLOUDY_PIXEL_PERCENTAGE").first())
    print("Selected image date:", image.date().format("YYYY-MM-dd").getInfo())
    print("Available bands:", image.bandNames().getInfo())
else:
    print("No matching images found.")
