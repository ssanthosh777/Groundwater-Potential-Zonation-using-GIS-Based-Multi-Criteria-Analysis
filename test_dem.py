import numpy as np
import geopandas as gpd
from shapely.geometry import shape, Point
from matplotlib.path import Path
import matplotlib.pyplot as plt

# 1. Read boundary
gdf = gpd.read_file("villupuram_boundary.geojson")
poly = gdf.geometry.iloc[0]
bounds = gdf.total_bounds # minx, miny, maxx, maxy
print("Villupuram bounds:", bounds)

# 2. Read HGT files (3601 x 3601 big-endian signed 16-bit)
def read_hgt(path):
    with open(path, "rb") as f:
        data = np.fromfile(f, dtype=">i2")
    return data.reshape((3601, 3601))

print("Loading N11E079 and N12E079...")
hgt_n11 = read_hgt("data/dem/N11E079.hgt") # Lat 11 to 12
hgt_n12 = read_hgt("data/dem/N12E079.hgt") # Lat 12 to 13

# Note: HGT rows go from North to South (row 0 is highest latitude).
# So N12 is North of N11.
# N12 row 3600 overlaps with N11 row 0.
stitched_elevation = np.vstack([hgt_n12[:-1, :], hgt_n11])
print("Stitched shape:", stitched_elevation.shape)
# Latitude ranges from 13.0 at row 0 to 11.0 at row 7200.
# Longitude ranges from 79.0 at col 0 to 80.0 at col 3600.

# 3. Subsample or crop to Villupuram bounding box with small buffer
minx, miny, maxx, maxy = bounds
pad = 0.05
min_lat, max_lat = max(11.0, miny - pad), min(13.0, maxy + pad)
min_lon, max_lon = max(79.0, minx - pad), min(80.0, maxx + pad)

# Row indices for Lat (13.0 at row 0, 11.0 at row 7200)
row_start = int((13.0 - max_lat) / 2.0 * 7200)
row_end = int((13.0 - min_lat) / 2.0 * 7200)
# Col indices for Lon (79.0 at col 0, 80.0 at col 3600)
col_start = int((min_lon - 79.0) * 3600)
col_end = int((max_lon - 79.0) * 3600)

cropped_dem = stitched_elevation[row_start:row_end, col_start:col_end]
print(f"Cropped DEM shape: {cropped_dem.shape}, Min elev: {cropped_dem.min()}m, Max elev: {cropped_dem.max()}m")

# Clean void values (-32768)
cropped_dem = np.where(cropped_dem < 0, 0, cropped_dem)
print(f"Cleaned DEM: Min: {cropped_dem.min()}m, Max: {cropped_dem.max()}m, Mean: {cropped_dem.mean():.1f}m")
