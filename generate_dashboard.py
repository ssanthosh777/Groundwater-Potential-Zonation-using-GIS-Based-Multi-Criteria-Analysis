import os
import base64

html_file = "outputs/index.html"

# Read images as base64 or relative links
img_names = [
    ("08_villupuram_final_gwpz_map.png", "Final Groundwater Potential Zone (GWPZ) Map", "Master result combining all 6 thematic layers using AHP weights"),
    ("09_thematic_layers_composite.png", "All 6 Thematic Criteria (Composite Slide)", "Slope, Drainage, Geomorphology, Soil, LULC, Rainfall side-by-side"),
    ("01_villupuram_dem_map.png", "Digital Elevation Model (SRTM 30m)", "NASA Shuttle Radar Topography Mission elevation data (0m to 536m)"),
    ("02_villupuram_slope_map.png", "Slope Map (Degrees)", "Criteria Weight: 23.52% - Flat plains (<3 deg) promote maximum recharge"),
    ("03_villupuram_drainage_density_map.png", "Drainage Density Map", "Criteria Weight: 16.76% - Evaluated in km/km2 across Thenpennai and Varahanadi basins"),
    ("04_villupuram_geomorphology_map.png", "Geomorphology / Lithology Map", "Criteria Weight: 34.31% - River alluvium, weathered pediplains vs Gingee granitic hills"),
    ("05_villupuram_soil_map.png", "Soil Texture Map", "Criteria Weight: 8.24% - River alluvium and red loamy soils dominate"),
    ("06_villupuram_lulc_map.png", "Land Use / Land Cover (LULC) Map", "Criteria Weight: 11.61% - Cropland, water tanks (Eri), scrub and settlements"),
    ("07_villupuram_rainfall_map.png", "Annual Rainfall Distribution Map", "Criteria Weight: 5.56% - Gradient from northeast coast to western interior")
]

gallery_cards = ""
for img_path, title, desc in img_names:
    full_path = f"maps/{img_path}"
    gallery_cards += f"""
    <div class="col-md-6 mb-4">
      <div class="card h-100 shadow-sm border-0 rounded-4 overflow-hidden">
        <a href="{full_path}" target="_blank">
          <img src="{full_path}" class="card-img-top" alt="{title}" style="max-height: 420px; object-fit: contain; background: #f8f9fa;">
        </a>
        <div class="card-body">
          <h5 class="card-title fw-bold text-primary">{title}</h5>
          <p class="card-text text-muted">{desc}</p>
          <a href="{full_path}" target="_blank" class="btn btn-sm btn-outline-primary rounded-pill">View Full High-Res 300 DPI</a>
        </div>
      </div>
    </div>
    """

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Groundwater Potential Zonation - Villupuram District</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
  <style>
    body {{ background-color: #f0f2f5; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }}
    .hero {{ background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); color: white; padding: 50px 20px; }}
    .badge-metric {{ font-size: 1.1rem; padding: 10px 18px; border-radius: 30px; }}
    .table-custom th {{ background-color: #2a5298; color: white; }}
  </style>
</head>
<body>

<div class="hero text-center mb-5 shadow">
  <div class="container">
    <span class="badge bg-warning text-dark mb-2 px-3 py-2 fw-bold">Cyber Security Department &bull; Mini Project</span>
    <h1 class="display-5 fw-bold">Groundwater Potential Zonation using GIS-Based Multi-Criteria Analysis</h1>
    <p class="lead">Study Area: Villupuram District, Tamil Nadu &bull; Methodology: Analytic Hierarchy Process (AHP)</p>
    <div class="d-flex justify-content-center gap-3 mt-4">
      <span class="badge bg-success badge-metric">AHP Consistency Ratio (CR): 1.62% (&lt; 10% Pass)</span>
      <span class="badge bg-info badge-metric text-dark">Data: NASA SRTM 30m Satellite DEM</span>
      <span class="badge bg-light text-dark badge-metric">Evaluated Area: 4,017.56 sq.km</span>
    </div>
  </div>
</div>

<div class="container pb-5">

  <!-- Area Statistics & AHP Table -->
  <div class="row mb-5">
    <div class="col-lg-6 mb-4">
      <div class="card shadow-sm border-0 rounded-4 h-100">
        <div class="card-header bg-white border-0 pt-4 px-4">
          <h4 class="fw-bold text-dark">📊 Groundwater Potential Zones (Results)</h4>
        </div>
        <div class="card-body px-4">
          <table class="table table-hover table-bordered table-custom">
            <thead>
              <tr>
                <th>Zone Class</th>
                <th>Potential Category</th>
                <th>Area (sq.km)</th>
                <th>Share (%)</th>
              </tr>
            </thead>
            <tbody>
              <tr class="table-danger">
                <td>Zone 1</td>
                <td><strong>Very Low Potential</strong></td>
                <td>313.20 km²</td>
                <td><strong>7.80%</strong></td>
              </tr>
              <tr class="table-warning">
                <td>Zone 2</td>
                <td><strong>Low Potential</strong></td>
                <td>661.17 km²</td>
                <td><strong>16.46%</strong></td>
              </tr>
              <tr class="table-light">
                <td>Zone 3</td>
                <td><strong>Moderate Potential</strong></td>
                <td>1,352.61 km²</td>
                <td><strong>33.67%</strong></td>
              </tr>
              <tr class="table-success">
                <td>Zone 4</td>
                <td><strong>High Potential</strong></td>
                <td>1,086.08 km²</td>
                <td><strong>27.03%</strong></td>
              </tr>
              <tr style="background-color: #c3e6cb;">
                <td>Zone 5</td>
                <td><strong>Very High Potential</strong></td>
                <td>604.50 km²</td>
                <td><strong>15.05%</strong></td>
              </tr>
              <tr class="fw-bold table-secondary">
                <td colspan="2">Total District Evaluated Area</td>
                <td>4,017.56 km²</td>
                <td>100.00%</td>
              </tr>
            </tbody>
          </table>
          <p class="text-muted small"><strong>Key Finding:</strong> 42.08% (~1,690 sq.km) of Villupuram possesses High to Very High groundwater potential, concentrated along the Thenpennai and Varahanadi river alluvial plains and fertile agricultural belts.</p>
        </div>
      </div>
    </div>

    <div class="col-lg-6 mb-4">
      <div class="card shadow-sm border-0 rounded-4 h-100">
        <div class="card-header bg-white border-0 pt-4 px-4">
          <h4 class="fw-bold text-dark">⚖️ AHP Criteria Weights (Saaty Method)</h4>
        </div>
        <div class="card-body px-4">
          <table class="table table-hover table-bordered table-custom">
            <thead>
              <tr>
                <th>Thematic Criterion</th>
                <th>Weight Fraction</th>
                <th>Weight (%)</th>
                <th>Role in Groundwater Recharge</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Geomorphology / Geology</strong></td>
                <td>0.3431</td>
                <td><strong>34.31%</strong></td>
                <td>Governs water storage, infiltration rate & porosity</td>
              </tr>
              <tr>
                <td><strong>Slope (Degrees)</strong></td>
                <td>0.2352</td>
                <td><strong>23.52%</strong></td>
                <td>Controls surface runoff velocity vs infiltration time</td>
              </tr>
              <tr>
                <td><strong>Drainage Density</strong></td>
                <td>0.1676</td>
                <td><strong>16.76%</strong></td>
                <td>Indicates runoff intensity vs sub-surface percolation</td>
              </tr>
              <tr>
                <td><strong>Land Use / Cover (LULC)</strong></td>
                <td>0.1161</td>
                <td><strong>11.61%</strong></td>
                <td>Vegetation promotes percolation; urban surfaces hinder</td>
              </tr>
              <tr>
                <td><strong>Soil Texture</strong></td>
                <td>0.0825</td>
                <td><strong>8.25%</strong></td>
                <td>Alluvial/sandy loam has high hydraulic conductivity</td>
              </tr>
              <tr>
                <td><strong>Annual Rainfall</strong></td>
                <td>0.0556</td>
                <td><strong>5.56%</strong></td>
                <td>Primary input source for natural aquifer replenishment</td>
              </tr>
              <tr class="fw-bold table-secondary">
                <td>Total Normalized Weight</td>
                <td>1.0000</td>
                <td>100.00%</td>
                <td>Consistent (CR = 1.62% &lt; 10%)</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <!-- Map Gallery -->
  <h3 class="fw-bold mb-4 text-dark">🗺️ Project Map Showcase (300 DPI Publication Quality)</h3>
  <div class="row">
    {gallery_cards}
  </div>

</div>

<footer class="bg-dark text-white py-4 text-center mt-5">
  <div class="container">
    <p class="mb-1">Groundwater Potential Zonation using GIS-Based Multi-Criteria Analysis</p>
    <small class="text-white-50">Villupuram District Study &bull; Generated with Python Geospatial Analytics & QGIS Integration</small>
  </div>
</footer>

</body>
</html>
"""

with open(html_file, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"Generated interactive dashboard: {html_file}")
