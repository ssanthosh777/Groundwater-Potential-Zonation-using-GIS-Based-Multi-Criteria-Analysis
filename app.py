import os
import sys
import json
import urllib.parse
from http.server import HTTPServer, SimpleHTTPRequestHandler
import joblib
import numpy as np
import rasterio

# Force UTF-8
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

PORT = 5000

# 1. Load trained ML Model
print("Loading trained Random Forest ML Model...")
model_path = "outputs/models/groundwater_rf_model.joblib"
bundle = joblib.load(model_path)
model = bundle["model"]
feature_names = bundle["feature_names"]

# 2. Open Raster datasets
raster_files = {
    "elevation": "outputs/geotiff/villupuram_dem.tif",
    "slope": "outputs/geotiff/villupuram_slope.tif",
    "drainage_density": "outputs/geotiff/villupuram_drainage_density.tif",
    "geomorphology": "outputs/geotiff/villupuram_geomorphology.tif",
    "soil_texture": "outputs/geotiff/villupuram_soil.tif",
    "lulc": "outputs/geotiff/villupuram_lulc.tif",
    "rainfall": "outputs/geotiff/villupuram_rainfall.tif"
}
rasters = {k: rasterio.open(v) for k, v in raster_files.items()}

zone_info = {
    1: {
        "name": "VERY LOW POTENTIAL",
        "badge": "badge-danger",
        "color": "#d73027",
        "yield": "< 50 LPM (Deep drilling required)",
        "borewell": "Not Recommended (Hard rock / High failure probability)",
        "action": "Surface contour bunding & rainwater harvesting required."
    },
    2: {
        "name": "LOW POTENTIAL",
        "badge": "badge-warning",
        "color": "#fc8d59",
        "yield": "50 - 100 LPM",
        "borewell": "Low to Moderate feasibility",
        "action": "Check dams and gully plugs recommended to recharge shallow fissures."
    },
    3: {
        "name": "MODERATE POTENTIAL",
        "badge": "badge-secondary",
        "color": "#fee08b",
        "yield": "100 - 180 LPM (Depth 60-90m)",
        "borewell": "Moderate feasibility (Seasonal variations expected)",
        "action": "Farm ponds and percolation tanks recommended."
    },
    4: {
        "name": "HIGH POTENTIAL",
        "badge": "badge-info",
        "color": "#91cf60",
        "yield": "180 - 300 LPM (Depth 30-60m)",
        "borewell": "Highly Feasible & Productive Aquifers",
        "action": "Maintain sustainable pumping rate; monitor seasonal drawdowns."
    },
    5: {
        "name": "VERY HIGH POTENTIAL",
        "badge": "badge-success",
        "color": "#1a9850",
        "yield": "> 300 LPM (Shallow water table)",
        "borewell": "Extremely Feasible (Excellent alluvial recharge)",
        "action": "Protect recharge corridor from contamination & industrial effluents."
    }
}

class GWPZRequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        
        # API: Predict by coordinates
        if parsed.path == "/api/predict":
            query = urllib.parse.parse_qs(parsed.query)
            try:
                lat = float(query.get("lat", [11.94])[0])
                lon = float(query.get("lon", [79.49])[0])
                
                # Sample rasters
                vals = []
                coords = [(lon, lat)]
                for feat in feature_names:
                    src = rasters[feat]
                    for v in src.sample(coords):
                        val = float(v[0])
                        if val == src.nodata or np.isnan(val) or (val < 0 and feat != "elevation"):
                            self.send_response(400)
                            self.send_header("Content-Type", "application/json")
                            self.end_headers()
                            self.wfile.write(json.dumps({
                                "error": f"Coordinates ({lat:.4f}, {lon:.4f}) lie outside Villupuram District boundary!"
                            }).encode("utf-8"))
                            return
                        vals.append(val)
                        break
                
                # ML Prediction
                X_in = np.array([vals])
                pred_zone = int(model.predict(X_in)[0])
                probs = model.predict_proba(X_in)[0]
                conf = float(probs[pred_zone - 1] * 100.0)
                
                resp = {
                    "status": "success",
                    "lat": lat,
                    "lon": lon,
                    "zone_class": pred_zone,
                    "zone_meta": zone_info[pred_zone],
                    "confidence": round(conf, 2),
                    "features": {
                        "elevation_m": round(vals[0], 1),
                        "slope_deg": round(vals[1], 2),
                        "drainage_density": round(vals[2], 2),
                        "geomorphology_rating": int(vals[3]),
                        "soil_rating": int(vals[4]),
                        "lulc_rating": int(vals[5]),
                        "rainfall_mm": round(vals[6], 1)
                    }
                }
                
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode("utf-8"))
                return
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
                return
        
        # API: Predict by manual features
        elif parsed.path == "/api/predict_custom":
            query = urllib.parse.parse_qs(parsed.query)
            try:
                vals = [
                    float(query.get("elevation", [40])[0]),
                    float(query.get("slope", [1.0])[0]),
                    float(query.get("drainage_density", [1.2])[0]),
                    float(query.get("geomorphology", [4])[0]),
                    float(query.get("soil_texture", [4])[0]),
                    float(query.get("lulc", [4])[0]),
                    float(query.get("rainfall", [1050])[0])
                ]
                X_in = np.array([vals])
                pred_zone = int(model.predict(X_in)[0])
                probs = model.predict_proba(X_in)[0]
                conf = float(probs[pred_zone - 1] * 100.0)
                
                resp = {
                    "status": "success",
                    "zone_class": pred_zone,
                    "zone_meta": zone_info[pred_zone],
                    "confidence": round(conf, 2)
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode("utf-8"))
                return
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
                return

        # Serve static HTML app
        if parsed.path in ["/", "/index.html"]:
            self.path = "/web_ui.html"
            
        return super().do_GET()

print(f"Starting Groundwater ML Prediction Server on http://localhost:{PORT}")
server = HTTPServer(("127.0.0.1", PORT), GWPZRequestHandler)
try:
    server.serve_forever()
except KeyboardInterrupt:
    print("Server stopped.")
