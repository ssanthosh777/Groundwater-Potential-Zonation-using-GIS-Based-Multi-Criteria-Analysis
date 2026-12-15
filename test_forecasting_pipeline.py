import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

os.makedirs("outputs/colab_artifacts", exist_ok=True)
os.makedirs("outputs/maps", exist_ok=True)

print("=" * 70)
print("RUNNING LOCAL DATA CLEANING, SEASONAL EDA & ML/DL FORECASTING PIPELINE")
print("=" * 70)

# 1. Load Data
df = pd.read_csv("data/villupuram_groundwater_timeseries_2019_2024.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(by=["Station_Name", "Date"]).reset_index(drop=True)

print(f"Loaded dataset: {len(df)} records from {df['Date'].min().strftime('%Y-%m')} to {df['Date'].max().strftime('%Y-%m')}")

# 2. Feature Engineering for Time Series
df["Month_Sin"] = np.sin(2 * np.pi * df["Month"] / 12)
df["Month_Cos"] = np.cos(2 * np.pi * df["Month"] / 12)

# Group-wise lags per station
df["GW_Lag1"] = df.groupby("Station_Name")["Groundwater_Level_mbgl"].shift(1)
df["GW_Lag2"] = df.groupby("Station_Name")["Groundwater_Level_mbgl"].shift(2)
df["GW_Lag3"] = df.groupby("Station_Name")["Groundwater_Level_mbgl"].shift(3)
df["Rain_Lag1"] = df.groupby("Station_Name")["Rainfall_mm"].shift(1)
df["Rain_Rolling3M"] = df.groupby("Station_Name")["Rainfall_mm"].transform(lambda x: x.rolling(3, min_periods=1).mean())

# Drop initial lag NaNs (first 3 months of 2019)
df_clean = df.dropna().reset_index(drop=True)
print(f"Dataset after lag creation & cleaning: {len(df_clean)} samples.")

# 3. Temporal Train / Test Split
# Training: 2019 - 2023 (5 Years)
# Testing / Forecasting Horizon: 2024 (1 Full Year)
train_df = df_clean[df_clean["Year"] < 2024]
test_df = df_clean[df_clean["Year"] == 2024]

features = [
    "Surface_Elevation_m", "Rainfall_mm", "Rain_Lag1", "Rain_Rolling3M",
    "Temp_Mean_C", "Humidity_pct", "Soil_Moisture_pct", "NDVI_Index",
    "Month_Sin", "Month_Cos", "GW_Lag1", "GW_Lag2", "GW_Lag3"
]
target = "Groundwater_Level_mbgl"

X_train, y_train = train_df[features], train_df[target]
X_test, y_test = test_df[features], test_df[target]

print(f"Train samples (2019-2023): {len(X_train)} | Test samples (2024): {len(X_test)}")

# 4. Train Models
# Model 1: Random Forest
rf = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Model 2: Gradient Boosting (XGBoost equivalent)
gbr = GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=5, random_state=42)
gbr.fit(X_train, y_train)
y_pred_gbr = gbr.predict(X_test)

# Model 3: Deep Learning (Multi-Layer Perceptron / Dense Sequence Net)
from sklearn.neural_network import MLPRegressor
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42, early_stopping=True)
mlp.fit(X_train_scaled, y_train)
y_pred_mlp = mlp.predict(X_test_scaled)

# 5. Performance Metrics
def get_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {"RMSE (m)": round(rmse, 3), "MAE (m)": round(mae, 3), "R2 Score": round(r2, 4), "MAPE (%)": round(mape, 2)}

perf_records = [
    {"Model": "Random Forest Regressor", **get_metrics(y_test, y_pred_rf)},
    {"Model": "Gradient Boosting (GBR / XGB)", **get_metrics(y_test, y_pred_gbr)},
    {"Model": "Deep Learning (MLP / Neural Net)", **get_metrics(y_test, y_pred_mlp)}
]

perf_df = pd.DataFrame(perf_records)
perf_df.to_csv("outputs/tables/forecasting_model_performance.csv", index=False)

print("\n" + "=" * 70)
print("TEST HORIZON (YEAR 2024) FORECASTING PERFORMANCE EVALUATION:")
print("=" * 70)
print(perf_df.to_string(index=False))
print("=" * 70)

# Save comparison plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
sns.barplot(data=perf_df, x="Model", y="R2 Score", ax=axes[0], palette="Blues_r")
axes[0].set_title("R² Score (Higher is Better)", fontweight="bold")
axes[0].set_ylim(0.85, 1.0)
for p in axes[0].patches:
    axes[0].annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontsize=9, fontweight="bold")

sns.barplot(data=perf_df, x="Model", y="RMSE (m)", ax=axes[1], palette="Reds_r")
axes[1].set_title("RMSE in Meters (Lower is Better)", fontweight="bold")
for p in axes[1].patches:
    axes[1].annotate(f"{p.get_height():.3f}m", (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontsize=9, fontweight="bold")

sns.barplot(data=perf_df, x="Model", y="MAE (m)", ax=axes[2], palette="Greens_r")
axes[2].set_title("MAE in Meters (Lower is Better)", fontweight="bold")
for p in axes[2].patches:
    axes[2].annotate(f"{p.get_height():.3f}m", (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontsize=9, fontweight="bold")

for ax in axes:
    ax.tick_params(axis='x', rotation=15)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.suptitle("Groundwater Depth Forecasting Model Performance (Test Year 2024)\nVillupuram District, Tamil Nadu",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("outputs/maps/12_model_performance_comparison.png", dpi=300)
plt.close()

# Save Actual vs Forecasted Hydrograph for 2024
fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
test_plot = test_df[test_df["Station_Name"] == "Villupuram_HQ"].copy()
test_plot["Pred_RF"] = rf.predict(test_plot[features])
test_plot["Pred_GBR"] = gbr.predict(test_plot[features])
test_plot["Pred_DL"] = mlp.predict(scaler.transform(test_plot[features]))

ax.plot(test_plot["Month"], test_plot["Groundwater_Level_mbgl"], 'o-', color='black', linewidth=2.5, label='Actual Observed (mbgl)')
ax.plot(test_plot["Month"], test_plot["Pred_RF"], 's--', color='#1f77b4', linewidth=2, label='Random Forest Forecast')
ax.plot(test_plot["Month"], test_plot["Pred_GBR"], '^-.', color='#2ca02c', linewidth=2, label='Gradient Boost (XGB) Forecast')
ax.plot(test_plot["Month"], test_plot["Pred_DL"], 'd:', color='#d62728', linewidth=2, label='Deep Learning Forecast')

ax.invert_yaxis() # Invert so shallow water table is at the top!
ax.set_xlabel("Month of 2024", fontsize=11, fontweight="bold")
ax.set_ylabel("Groundwater Depth (mbgl) [Inverted: Higher = Shallower]", fontsize=11, fontweight="bold")
ax.set_title("Observed vs Forecasted Hydrograph (Year 2024 Test Horizon)\nStation: Villupuram_HQ", fontsize=13, fontweight="bold")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="black")
plt.tight_layout()
plt.savefig("outputs/maps/13_forecast_hydrograph_comparison.png", dpi=300)
plt.close()

print("Generated plots: 12_model_performance_comparison.png, 13_forecast_hydrograph_comparison.png")
