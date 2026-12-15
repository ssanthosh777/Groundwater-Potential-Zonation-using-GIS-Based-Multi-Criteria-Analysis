import os
import requests
import json
import geopandas as gpd
from shapely.geometry import LineString

os.makedirs("data/drainage", exist_ok=True)
drainage_file = "data/drainage/villupuram_rivers.geojson"

if not os.path.exists(drainage_file):
    print("Fetching drainage network (rivers, streams, canals) from Overpass API...")
    query = """[out:json][timeout:60];
(
  way["waterway"](11.75,79.15,12.46,80.02);
);
out geom;"""
    url = "https://overpass-api.de/api/interpreter"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AcademicResearch/1.0",
        "Referer": "https://overpass-turbo.eu/"
    }
    r = requests.post(url, data={"data": query}, headers=headers, timeout=90)
    print("Status:", r.status_code)
    if r.status_code == 200:
        data = r.json()
        features = []
        for element in data.get("elements", []):
            if "geometry" in element and len(element["geometry"]) >= 2:
                coords = [(pt["lon"], pt["lat"]) for pt in element["geometry"]]
                props = element.get("tags", {})
                features.append({
                    "type": "Feature",
                    "properties": props,
                    "geometry": {
                        "type": "LineString",
                        "coordinates": coords
                    }
                })
        fc = {"type": "FeatureCollection", "features": features}
        with open(drainage_file, "w") as f:
            json.dump(fc, f)
        print(f"Saved {len(features)} drainage lines to {drainage_file}!")
    else:
        print("Overpass query failed, status:", r.status_code)
else:
    print("Drainage file already exists.")
