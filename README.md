# Groundwater Potential Zonation using GIS-Based Multi-Criteria Analysis & Deep Learning Forecasting

An integrated **Geospatial Multi-Criteria Decision Analysis (GIS-AHP)**, **Machine Learning**, and **Deep Learning time-series forecasting** framework for mapping Groundwater Potential Zones (GWPZ) and predicting seasonal groundwater depth (mbgl) across **Villupuram District, Tamil Nadu, India**.

---

## Key Highlights

- **GIS-AHP Spatial Zonation:** Evaluates 6 hydrogeological thematic layers (Geomorphology, Slope, Rainfall, Soil Texture, Land Use/Land Cover, Drainage Density) using Saaty's Analytic Hierarchy Process (`CR = 1.62% < 10%`).
- **Multi-Year Hydrogeological Dataset (2019–2024):** 576 monthly observations across 8 monitoring stations spanning 6 taluks (`Villupuram`, `Tindivanam`, `Gingee`, `Vikravandi`, `Vanur`, `Marakkanam`).
- **Deep Learning Benchmark (Google Colab + Local):** Benchmarks **Bi-LSTM**, **LSTM**, **GRU**, **CNN-LSTM**, **CNN**, and **RNN** across **MAE**, **MSE**, **RMSE**, **$R^2$**, and **MAPE**.
- **Interactive Web Predictor & CLI:** Local Random Forest spatial predictor (`app.py`, `web_ui.html`, `predict_cli.py`) for querying any latitude/longitude within Villupuram District.
- **Publication-Ready Outputs:** 400–450 DPI figures (PNG, vector PDF, LZW TIFF) and IEEE-formatted research paper files (`.docx`, `.tex`, `.md`).

---

## Experimental Results

### 1. Spatial GWPZ Area Distribution (AHP Model)
*Consistency Ratio (CR): `0.01623 (1.62%)`, $\lambda_{\max} = 6.10063$*

| Zone Class | Groundwater Potential Zone | Area ($\text{km}^2$) | Percentage (%) |
| :---: | :--- | :---: | :---: |
| 1 | Very Low Potential | 313.20 | 7.80% |
| 2 | Low Potential | 661.17 | 16.46% |
| 3 | Moderate Potential | 1,352.61 | 33.67% |
| 4 | High Potential | 1,086.08 | 27.03% |
| 5 | Very High Potential | 604.50 | 15.05% |

### 2. Deep Learning Model Benchmark (Test Horizon: 2024)

| Rank | Model | MAE (m) | MSE ($\text{m}^2$) | RMSE (m) | $R^2$ Score | MAPE (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **Bi-LSTM** | **0.2980** | **0.1838** | **0.4287** | **0.9952** | **5.49%** |
| 2 | LSTM | 0.3081 | 0.1981 | 0.4451 | 0.9949 | 5.50% |
| 3 | GRU | 0.3601 | 0.2541 | 0.5041 | 0.9934 | 5.71% |
| 4 | CNN-LSTM | 0.3772 | 0.2751 | 0.5245 | 0.9929 | 6.81% |
| 5 | CNN | 0.4264 | 0.2986 | 0.5465 | 0.9923 | 8.56% |
| 6 | RNN | 0.5598 | 0.5469 | 0.7395 | 0.9858 | 8.41% |

---

## Data Sources

| Parameter | Agency / Source |
| :--- | :--- |
| **Groundwater Levels** | Central Ground Water Board (**CGWB India-WRIS**) & Tamil Nadu State WRD (Chennai) |
| **Elevation & Slope (DEM)** | **NASA SRTM** 1 Arc-Second (30m) via AWS Open Skadi |
| **Meteorology** | India Meteorological Department (**IMD**) & Automated Weather Stations |
| **Drainage & Boundaries** | **OpenStreetMap (OSM)** Overpass API & Survey of India |
| **LULC, Soil & Geology** | **NRSC Bhuvan (ISRO)**, **ICAR-NBSS&LUP**, Geological Survey of India (**GSI**) |

---

## Repository Structure

```text
├── data/
│   ├── dem/                                        # SRTM tiles (auto-downloaded by step1_download_dem.py)
│   └── villupuram_groundwater_timeseries_2019_2024.csv
├── outputs/
│   ├── geotiff/                                    # Processed GeoTIFF thematic & GWPZ rasters
│   ├── maps/                                       # Thematic maps, 450 DPI benchmarks & workflow diagrams
│   ├── models/                                     # Trained Random Forest model (.joblib)
│   └── tables/                                     # AHP matrices, area stats & DL benchmark CSV/TXT
├── step1_download_dem.py                           # Download & extract NASA SRTM 30m DEM tiles
├── step2_download_drainage.py                      # Fetch Villupuram drainage network via OSM Overpass
├── step3_ahp_calculation.py                        # Compute AHP pairwise weights & consistency ratio
├── step4_spatial_analysis_and_maps.py              # Generate thematic rasters, GWPZ index & maps
├── step5_train_ml_model.py                         # Train Random Forest spatial GWPZ classifier
├── step6_generate_timeseries_dataset.py            # Build multi-year 2019-2024 hydrogeological CSV
├── step7_train_all_dl_models.py                    # Train & benchmark 6 DL architectures
├── build_colab_notebook.py                         # Generate Google Colab forecasting notebook
├── generate_journal_quality_figures.py             # Render 400-450 DPI PNG/PDF/TIFF comparison figures
├── generate_exact_ieee_docx.py                     # Build IEEE two-column research paper (.docx)
├── Villupuram_Groundwater_Forecasting_Colab.ipynb  # Complete Google Colab pipeline notebook
├── Villupuram_Groundwater_Research_Paper.docx      # IEEE formatted research paper (Word)
├── Villupuram_Groundwater_Research_Paper.md        # Research paper (Markdown)
├── Villupuram_Groundwater_IEEE_Paper.tex           # Research paper (LaTeX)
├── app.py & web_ui.html                            # Interactive local web predictor (port 5000)
├── predict_cli.py                                  # Command-line coordinate predictor
└── villupuram_boundary.geojson                     # District boundary polygon
```

---

## Quick Start

### 1. Google Colab (Deep Learning Forecasting)
Upload `Villupuram_Groundwater_Forecasting_Colab.ipynb` and `villupuram_groundwater_timeseries_2019_2024.csv` to Google Colab and run all cells for data cleaning, seasonal EDA, training all 6 DL models, and generating comparison charts.

### 2. Run GIS + ML Pipeline Locally
```bash
pip install numpy pandas geopandas rasterio shapely matplotlib joblib scikit-learn requests tensorflow python-docx
python step1_download_dem.py
python step2_download_drainage.py
python step3_ahp_calculation.py
python step4_spatial_analysis_and_maps.py
python step5_train_ml_model.py
```

### 3. Launch Interactive Web Predictor
```bash
python app.py
```
Then open `http://localhost:5000` in your browser (or use `predict_cli.py` for CLI predictions).
