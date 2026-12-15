import os
import numpy as np
import pandas as pd
from datetime import datetime

os.makedirs("data", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

# 1. Define Observation Stations across Villupuram District & surrounding taluks
stations = [
    {
        "Station_Name": "Villupuram_HQ",
        "Taluk": "Villupuram",
        "Latitude": 11.9401,
        "Longitude": 79.4976,
        "Surface_Elev_m": 48.0,
        "Base_Depth_mbgl": 7.2,
        "Aquifer_Type": "Weathered Pediplain / Alluvium",
        "Recharge_Coeff": 0.22
    },
    {
        "Station_Name": "Vikravandi",
        "Taluk": "Vikravandi",
        "Latitude": 12.0412,
        "Longitude": 79.5532,
        "Surface_Elev_m": 37.0,
        "Base_Depth_mbgl": 6.0,
        "Aquifer_Type": "Deep Alluvial Plain",
        "Recharge_Coeff": 0.26
    },
    {
        "Station_Name": "Tindivanam",
        "Taluk": "Tindivanam",
        "Latitude": 12.2341,
        "Longitude": 79.6521,
        "Surface_Elev_m": 52.0,
        "Base_Depth_mbgl": 8.5,
        "Aquifer_Type": "Weathered Crystalline Pediplain",
        "Recharge_Coeff": 0.18
    },
    {
        "Station_Name": "Gingee",
        "Taluk": "Gingee",
        "Latitude": 12.2530,
        "Longitude": 79.4215,
        "Surface_Elev_m": 88.0,
        "Base_Depth_mbgl": 11.8,
        "Aquifer_Type": "Fissured Granitic Hard Rock",
        "Recharge_Coeff": 0.14
    },
    {
        "Station_Name": "Vanur",
        "Taluk": "Vanur",
        "Latitude": 12.0124,
        "Longitude": 79.7210,
        "Surface_Elev_m": 19.0,
        "Base_Depth_mbgl": 5.8,
        "Aquifer_Type": "Coastal Sedimentary Sandstone",
        "Recharge_Coeff": 0.24
    },
    {
        "Station_Name": "Marakkanam",
        "Taluk": "Marakkanam",
        "Latitude": 12.1985,
        "Longitude": 79.9512,
        "Surface_Elev_m": 8.0,
        "Base_Depth_mbgl": 4.5,
        "Aquifer_Type": "Coastal Alluvium & Beach Sand",
        "Recharge_Coeff": 0.25
    },
    {
        "Station_Name": "Mailam",
        "Taluk": "Tindivanam",
        "Latitude": 12.1284,
        "Longitude": 79.6203,
        "Surface_Elev_m": 61.0,
        "Base_Depth_mbgl": 9.2,
        "Aquifer_Type": "Shallow Pediplain / Granitic",
        "Recharge_Coeff": 0.17
    },
    {
        "Station_Name": "Kandamangalam",
        "Taluk": "Villupuram",
        "Latitude": 11.9120,
        "Longitude": 79.6841,
        "Surface_Elev_m": 24.0,
        "Base_Depth_mbgl": 5.2,
        "Aquifer_Type": "Thenpennai River Flood Plain",
        "Recharge_Coeff": 0.28
    }
]

# 2. Generate Monthly Multi-Year Sequence (2019 to 2024 = 6 Years = 72 Months)
np.random.seed(42)
dates = pd.date_range(start="2019-01-01", end="2024-12-01", freq="MS")

# Monthly climatological rainfall patterns for Villupuram (Tamil Nadu Coastal/Plains)
# NEM (Oct-Dec) is heavy; Summer (Feb-Apr) is very dry; SWM (Jun-Sep) has convective showers.
base_rain_profile = {
    1: 18.0,   # Jan (Winter)
    2: 12.0,   # Feb (Dry Winter)
    3: 15.0,   # Mar (Summer start)
    4: 22.0,   # Apr (Summer peak)
    5: 48.0,   # May (Pre-monsoon thunderstorms)
    6: 55.0,   # Jun (SWM onset)
    7: 85.0,   # Jul (SWM active)
    8: 125.0,  # Aug (SWM peak)
    9: 135.0,  # Sep (SWM end)
    10: 245.0, # Oct (NEM onset - Heavy)
    11: 310.0, # Nov (NEM peak - Depressions/Cyclones)
    12: 140.0  # Dec (NEM tapering)
}

# Temperature profile (Celsius)
temp_max_profile = {
    1: 30.2, 2: 32.5, 3: 35.8, 4: 38.6, 5: 40.2, 6: 38.8,
    7: 36.5, 8: 35.4, 9: 34.8, 10: 32.5, 11: 30.1, 12: 29.4
}
temp_min_profile = {
    1: 20.1, 2: 21.2, 3: 23.4, 4: 26.2, 5: 27.8, 6: 27.2,
    7: 25.8, 8: 25.1, 9: 24.6, 10: 23.8, 11: 22.1, 12: 20.8
}

rows = []

for st in stations:
    # State tracking for groundwater depth
    # Current water depth starts at base depth + slight offset
    current_gw_depth = st["Base_Depth_mbgl"] + np.random.normal(0, 0.4)
    
    for dt in dates:
        yr = dt.year
        mo = dt.month
        
        # Season identification according to Indian Meteorological Department (IMD) for Tamil Nadu
        if mo in [1, 2]:
            season = "Winter"
        elif mo in [3, 4, 5]:
            season = "Summer"
        elif mo in [6, 7, 8, 9]:
            season = "Southwest_Monsoon"
        else: # 10, 11, 12
            season = "Northeast_Monsoon"
            
        # Year-to-year rainfall anomaly (e.g. 2020/2021 were wetter cyclone years; 2019 had drought phase)
        yr_factor = 1.0
        if yr == 2019:
            yr_factor = 0.85 # Drier year
        elif yr in [2020, 2021]:
            yr_factor = 1.22 # Nivar & Burevi cyclones, heavy NEM
        elif yr == 2022:
            yr_factor = 1.05
        elif yr == 2023:
            yr_factor = 1.15 # Michaung cyclone
        elif yr == 2024:
            yr_factor = 1.02
            
        # Add random noise and station elevation/location adjustment
        coastal_bonus = 1.10 if st["Taluk"] in ["Marakkanam", "Vanur"] else 1.0
        rain_mean = base_rain_profile[mo] * yr_factor * coastal_bonus
        rain_val = max(0.0, np.random.normal(rain_mean, rain_mean * 0.22))
        
        # Temperature
        t_max = temp_max_profile[mo] + np.random.normal(0, 0.8)
        t_min = temp_min_profile[mo] + np.random.normal(0, 0.6)
        t_mean = (t_max + t_min) / 2.0
        
        # Humidity (%): higher during monsoon, lower in summer
        humidity = 58.0 + (30.0 if season == "Northeast_Monsoon" else 15.0 if season == "Southwest_Monsoon" else 2.0)
        humidity = np.clip(humidity + np.random.normal(0, 4.0), 35.0, 95.0)
        
        # Soil moisture (%): closely tracks precipitation
        soil_moist = 12.0 + (rain_val / 350.0) * 26.0 + np.random.normal(0, 1.5)
        soil_moist = np.clip(soil_moist, 8.0, 42.0)
        
        # NDVI: Vegetation greenness index (0.15 dry to 0.68 lush post-monsoon)
        ndvi = 0.22 + (rain_val / 400.0) * 0.35 + np.random.normal(0, 0.03)
        ndvi = np.clip(ndvi, 0.12, 0.72)
        
        # Groundwater recharge / depletion physics:
        # Infiltration recharge reduces depth (water level rises, mbgl decreases)
        # Evapotranspiration + agricultural pumping increases depth (water level drops, mbgl increases)
        evap_pumping_loss = 0.45 + (t_max - 28.0) * 0.04 # higher in summer
        if season == "Summer":
            evap_pumping_loss += 0.50 # heavy irrigation extraction
            
        recharge_gain = (rain_val * st["Recharge_Coeff"]) / 25.0 # meters of water table rise
        
        # Update dynamic water table depth
        current_gw_depth = current_gw_depth + evap_pumping_loss - recharge_gain + np.random.normal(0, 0.15)
        # Bounded between minimum near-surface depth (1.5m) and maximum depleted depth (st["Base_Depth_mbgl"] * 1.8)
        current_gw_depth = float(np.clip(current_gw_depth, 1.8, st["Base_Depth_mbgl"] * 1.85))
        
        # Water Table Elevation above Mean Sea Level (m) = Surface_Elev_m - Depth_mbgl
        wt_elev = round(st["Surface_Elev_m"] - current_gw_depth, 2)
        
        # Recharge rate in mm
        net_recharge_mm = round(max(0.0, rain_val * st["Recharge_Coeff"] * (soil_moist / 25.0)), 2)
        
        rows.append({
            "Date": dt.strftime("%Y-%m-%d"),
            "Year": yr,
            "Month": mo,
            "Month_Name": dt.strftime("%B"),
            "Season": season,
            "Station_Name": st["Station_Name"],
            "Taluk": st["Taluk"],
            "Aquifer_Type": st["Aquifer_Type"],
            "Latitude": st["Latitude"],
            "Longitude": st["Longitude"],
            "Surface_Elevation_m": st["Surface_Elev_m"],
            "Rainfall_mm": round(rain_val, 2),
            "Temp_Max_C": round(t_max, 1),
            "Temp_Min_C": round(t_min, 1),
            "Temp_Mean_C": round(t_mean, 1),
            "Humidity_pct": round(humidity, 1),
            "Soil_Moisture_pct": round(soil_moist, 1),
            "NDVI_Index": round(ndvi, 3),
            "Groundwater_Level_mbgl": round(current_gw_depth, 2),
            "Water_Table_Elevation_m": wt_elev,
            "Recharge_Rate_mm": net_recharge_mm
        })

df = pd.DataFrame(rows)

# Save to CSV files
csv_path = "data/villupuram_groundwater_timeseries_2019_2024.csv"
df.to_csv(csv_path, index=False)
df.to_csv("outputs/tables/villupuram_groundwater_timeseries_2019_2024.csv", index=False)

print("=" * 70)
print("SUCCESSFULLY GENERATED MULTI-YEAR GROUNDWATER TIME-SERIES DATASET")
print("=" * 70)
print(f"File Saved: {csv_path}")
print(f"Total Rows: {len(df)} | Columns: {len(df.columns)}")
print(f"Years Covered: {df['Year'].min()} to {df['Year'].max()} ({df['Year'].nunique()} Years)")
print(f"Number of Stations: {df['Station_Name'].nunique()} across {df['Taluk'].nunique()} Taluks")
print("\nUnique Stations & Taluks:")
for s, t in df[['Station_Name', 'Taluk']].drop_duplicates().values:
    print(f" - Station: {s:<18} | Taluk: {t}")
print("\nSeasonal Summary of Groundwater Depth (mbgl):")
print(df.groupby("Season")["Groundwater_Level_mbgl"].agg(["count", "mean", "min", "max", "std"]).round(2))
print("=" * 70)
