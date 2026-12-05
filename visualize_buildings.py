
import geopandas as gpd
import pydeck as pdk

FILE = "data/raw/buildings/peenya_buildings.geojson"

print("Loading building footprints...")

buildings = gpd.read_file(FILE)

print("Total buildings:", len(buildings))
print("Coordinate system:", buildings.crs)

buildings = buildings.to_crs("EPSG:4326")

buildings["longitude"] = buildings.geometry.centroid.x
buildings["latitude"] = buildings.geometry.centroid.y

layer = pdk.Layer(
    "GeoJsonLayer",
    data=buildings.__geo_interface__,
    get_fill_color=[255, 140, 0, 150],
    get_line_color=[30, 30, 30],
    line_width_min_pixels=1,
    pickable=True,
    auto_highlight=True
)

view = pdk.ViewState(
    latitude=13.03,
    longitude=77.52,
    zoom=13,
    pitch=0
)

deck = pdk.Deck(
    layers=[layer],
    initial_view_state=view,
    tooltip={"text": "Building footprint"}
)

deck.to_html("outputs/peenya_buildings_map.html")

print("Map generated successfully!")
print("Open outputs/peenya_buildings_map.html in your browser.")
