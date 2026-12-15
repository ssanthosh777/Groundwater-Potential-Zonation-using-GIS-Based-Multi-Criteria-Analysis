import os
import sys
import argparse
import joblib
import numpy as np
import rasterio

# Ensure utf-8 encoding for Windows terminals
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Load trained model bundle
model_path = "outputs/models/groundwater_rf_model.joblib"
if not os.path.exists(model_path):
    print("Error: Model not trained yet. Run step5_train_ml_model.py first.")
    sys.exit(1)

bundle = joblib.load(model_path)
model = bundle["model"]
feature_names = bundle["feature_names"]

# Open raster bands for coordinate lookup
raster_files = {
    "elevation": "outputs/geotiff/villupuram_dem.tif",
    "slope": "outputs/geotiff/villupuram_slope.tif",
    "drainage_density": "outputs/geotiff/villupuram_drainage_density.tif",
    "geomorphology": "outputs/geotiff/villupuram_geomorphology.tif",
    "soil_texture": "outputs/geotiff/villupuram_soil.tif",
    "lulc": "outputs/geotiff/villupuram_lulc.tif",
    "rainfall": "outputs/geotiff/villupuram_rainfall.tif"
}

raster_datasets = {k: rasterio.open(v) for k, v in raster_files.items()}

zone_info = {
    1: {
        "name": "VERY LOW POTENTIAL",
        "borewell": "Not Recommended (Hard rock / high failure rate)",
        "action": "Rainwater harvesting & surface contour bunding required."
    },
    2: {
        "name": "LOW POTENTIAL",
        "borewell": "Low Yield expected (< 50 LPM, deep drilling required)",
        "action": "Check dams and gully plugs recommended to recharge shallow fissures."
    },
    3: {
        "name": "MODERATE POTENTIAL",
        "borewell": "Moderate Yield (50 - 150 LPM, depth ~60-90m)",
        "action": "Farm ponds and percolation tanks recommended."
    },
    4: {
        "name": "HIGH POTENTIAL",
        "borewell": "Highly Feasible (Good yield 150 - 300 LPM, depth ~30-60m)",
        "action": "Maintain sustainable pumping rate, monitor seasonal drawdowns."
    },
    5: {
        "name": "VERY HIGH POTENTIAL",
        "borewell": "Extremely Feasible (High discharge > 300 LPM, shallow aquifers)",
        "action": "Protect recharge corridor from contamination & industrial effluents."
    }
}

def predict_by_coordinates(lat, lon):
    print("=" * 65)
    print(f"GROUNDWATER PREDICTION FOR COORDINATES: Lat {lat:.4f} N, Lon {lon:.4f} E")
    print("=" * 65)
    
    # Sample rasters
    vals = []
    coords = [(lon, lat)]
    for feat in feature_names:
        src = raster_datasets[feat]
        for val in src.sample(coords):
            v = val[0]
            if v == src.nodata or np.isnan(v) or (v < 0 and feat != 'elevation'):
                print(f"Error: Coordinates ({lat}, {lon}) lie outside Villupuram District boundary!")
                return None
            vals.append(float(v))
            break
            
    # Features extracted
    elev, slope, drain, geom, soil, lulc, rain = vals
    print(f"[*] Extracted Satellite GIS Features at this location:")
    print(f"  - Elevation          : {elev:.1f} meters (MSL)")
    print(f"  - Slope              : {slope:.2f} degrees")
    print(f"  - Drainage Density   : {drain:.2f} km/km2")
    print(f"  - Geomorphology Class: Rating {int(geom)} / 5")
    print(f"  - Soil Texture Class : Rating {int(soil)} / 5")
    print(f"  - LULC Class         : Rating {int(lulc)} / 5")
    print(f"  - Annual Rainfall    : {rain:.1f} mm")
    print("-" * 65)
    
    X_input = np.array([vals])
    pred_zone = int(model.predict(X_input)[0])
    probs = model.predict_proba(X_input)[0]
    conf = probs[pred_zone - 1] * 100.0
    
    z_meta = zone_info[pred_zone]
    print(f"[>] MACHINE LEARNING PREDICTION (Random Forest Classifier):")
    print(f"  -> PREDICTED ZONE   : {z_meta['name']} (Zone {pred_zone})")
    print(f"  -> MODEL CONFIDENCE : {conf:.2f}%")
    print(f"  -> BOREWELL STATUS  : {z_meta['borewell']}")
    print(f"  -> RECOMMENDATION   : {z_meta['action']}")
    print("=" * 65)
    return pred_zone, conf

def predict_by_custom_values(elev, slope, drain, geom, soil, lulc, rain):
    print("=" * 65)
    print("GROUNDWATER PREDICTION FOR CUSTOM USER INPUT VALUES")
    print("=" * 65)
    X_input = np.array([[elev, slope, drain, geom, soil, lulc, rain]])
    pred_zone = int(model.predict(X_input)[0])
    probs = model.predict_proba(X_input)[0]
    conf = probs[pred_zone - 1] * 100.0
    
    z_meta = zone_info[pred_zone]
    print(f"[>] MACHINE LEARNING PREDICTION (Random Forest Classifier):")
    print(f"  -> PREDICTED ZONE   : {z_meta['name']} (Zone {pred_zone})")
    print(f"  -> MODEL CONFIDENCE : {conf:.2f}%")
    print(f"  -> BOREWELL STATUS  : {z_meta['borewell']}")
    print(f"  -> RECOMMENDATION   : {z_meta['action']}")
    print("=" * 65)
    return pred_zone, conf

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Groundwater Potential using trained Random Forest ML model.")
    parser.add_argument("--lat", type=float, help="Latitude (e.g. 11.94)")
    parser.add_argument("--lon", type=float, help="Longitude (e.g. 79.49)")
    args = parser.parse_args()
    
    if args.lat is not None and args.lon is not None:
        predict_by_coordinates(args.lat, args.lon)
    else:
        # Interactive mode
        print("\n" + "=" * 65)
        print("💧 GROUNDWATER POTENTIAL MACHINE LEARNING PREDICTOR")
        print("   Study Area: Villupuram District, Tamil Nadu")
        print("=" * 65)
        print("Choose input mode:")
        print(" [1] Enter Coordinates (Latitude & Longitude) in Villupuram")
        print(" [2] Enter Custom Thematic Parameter Values")
        print(" [3] Run Demo with Pre-configured Landmark Locations")
        
        choice = input("\nEnter choice [1/2/3] (default 3): ").strip()
        if choice == "1":
            try:
                lat = float(input("Enter Latitude (°N, e.g. 11.94): "))
                lon = float(input("Enter Longitude (°E, e.g. 79.49): "))
                predict_by_coordinates(lat, lon)
            except Exception as e:
                print("Invalid input:", e)
        elif choice == "2":
            try:
                e = float(input("Elevation (meters MSL, e.g. 45): "))
                s = float(input("Slope (degrees, e.g. 1.2): "))
                d = float(input("Drainage Density (km/km2, e.g. 1.5): "))
                g = float(input("Geomorphology Rating (1 to 5, e.g. 4): "))
                st = float(input("Soil Texture Rating (1 to 5, e.g. 4): "))
                l = float(input("LULC Rating (1 to 5, e.g. 4): "))
                r = float(input("Annual Rainfall (mm, e.g. 1050): "))
                predict_by_custom_values(e, s, d, g, st, l, r)
            except Exception as e:
                print("Invalid input:", e)
        else:
            print("\nRunning Demo for 4 Major Landmarks in Villupuram:\n")
            # 1. Vikravandi (Agricultural & Alluvial Plain)
            print("--- DEMO 1: VIKRAVANDI (Agricultural & River Plain) ---")
            predict_by_coordinates(12.04, 79.55)
            
            # 2. Villupuram Town HQ (District Headquarters)
            print("\n--- DEMO 2: VILLUPURAM TOWN (District Headquarters) ---")
            predict_by_coordinates(11.94, 79.49)
            
            # 3. Vanur (Eastern Coastal Plain)
            print("\n--- DEMO 3: VANUR (Eastern Coastal Plains) ---")
            predict_by_coordinates(12.01, 79.72)

            # 4. Gingee Hills (Granitic Hills / High Runoff)
            print("\n--- DEMO 4: GINGEE (Rocky Granitic Terrain) ---")
            predict_by_coordinates(12.25, 79.42)
