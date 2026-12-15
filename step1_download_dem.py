import os
import gzip
import requests
import json
import numpy as np
import geopandas as gpd
from shapely.geometry import shape, Point
import matplotlib.pyplot as plt

os.makedirs("data/dem", exist_ok=True)
os.makedirs("outputs/maps", exist_ok=True)

# 1. Download SRTM tiles covering Villupuram (Lat: 11-13N, Lon: 79-80E)
tiles = ["N11E079", "N12E079", "N11E080", "N12E080"]
base_url = "https://s3.amazonaws.com/elevation-tiles-prod/skadi"

dem_data = {}

for tile in tiles:
    lat_prefix = tile[:3]
    gz_filename = f"data/dem/{tile}.hgt.gz"
    hgt_filename = f"data/dem/{tile}.hgt"
    
    if not os.path.exists(hgt_filename):
        print(f"Downloading {tile} DEM...")
        url = f"{base_url}/{lat_prefix}/{tile}.hgt.gz"
        r = requests.get(url, stream=True)
        if r.status_code == 200:
            with open(gz_filename, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024*1024):
                    if chunk:
                        f.write(chunk)
            # Decompress
            with gzip.open(gz_filename, "rb") as gz_in:
                with open(hgt_filename, "wb") as hgt_out:
                    hgt_out.write(gz_in.read())
            print(f"Extracted {hgt_filename}")
        else:
            print(f"Failed to download {tile}, status code: {r.status_code}")
    else:
        print(f"Tile {tile} already exists.")

print("All DEM tiles ready!")
