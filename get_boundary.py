import requests
import json
import geopandas as gpd

headers = {'User-Agent': 'GroundwaterVillupuramProject/1.0'}
url = 'https://nominatim.openstreetmap.org/search?q=Viluppuram+District,+Tamil+Nadu&format=json&polygon_geojson=1'
r = requests.get(url, headers=headers)
items = r.json()

print(f"Total results from Nominatim: {len(items)}")

saved = False
for idx, item in enumerate(items):
    display_name = item.get('display_name', '')
    geom = item.get('geojson', {})
    geom_type = geom.get('type')
    print(f"[{idx}] {display_name} | Type: {geom_type}")
    
    if geom_type in ['Polygon', 'MultiPolygon']:
        feature_collection = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {
                    "district": "Villupuram",
                    "state": "Tamil Nadu",
                    "country": "India"
                },
                "geometry": geom
            }]
        }
        with open("villupuram_boundary.geojson", "w") as f:
            json.dump(feature_collection, f, indent=2)
        print("Successfully saved villupuram_boundary.geojson!")
        
        # Test loading with geopandas
        gdf = gpd.read_file("villupuram_boundary.geojson")
        print("GeoDataFrame info:")
        print(gdf.bounds)
        saved = True
        break

if not saved:
    print("Could not find polygon geometry, checking fallback...")
