import os
import joblib
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay

os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/maps", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

print("=" * 60)
print("TRAINING MACHINE LEARNING MODEL FOR GROUNDWATER PREDICTION")
print("ALGORITHM: RANDOM FOREST CLASSIFIER (SPATIAL SAMPLING)")
print("=" * 60)

# 1. Load Rasters
def load_band(path):
    with rasterio.open(path) as src:
        data = src.read(1)
        nodata = src.nodata
    return data, nodata

elev, nd = load_band("outputs/geotiff/villupuram_dem.tif")
slope, _ = load_band("outputs/geotiff/villupuram_slope.tif")
drain, _ = load_band("outputs/geotiff/villupuram_drainage_density.tif")
geom, _  = load_band("outputs/geotiff/villupuram_geomorphology.tif")
soil, _  = load_band("outputs/geotiff/villupuram_soil.tif")
lulc, _  = load_band("outputs/geotiff/villupuram_lulc.tif")
rain, _  = load_band("outputs/geotiff/villupuram_rainfall.tif")
zones, _ = load_band("outputs/geotiff/villupuram_gwpz_zones.tif")

# 2. Extract Valid Pixel Indices
valid_mask = (zones > 0) & (zones <= 5) & (elev >= 0)
valid_rows, valid_cols = np.where(valid_mask)
n_total_pixels = len(valid_rows)
print(f"Total valid spatial pixels: {n_total_pixels}")

# Sample 30,000 spatial points for training & testing
sample_size = min(30000, n_total_pixels)
np.random.seed(42)
sampled_idx = np.random.choice(n_total_pixels, size=sample_size, replace=False)
s_rows = valid_rows[sampled_idx]
s_cols = valid_cols[sampled_idx]

# 3. Create Dataset DataFrame
feature_names = [
    "elevation",
    "slope",
    "drainage_density",
    "geomorphology",
    "soil_texture",
    "lulc",
    "rainfall"
]

X = np.column_stack([
    elev[s_rows, s_cols],
    slope[s_rows, s_cols],
    drain[s_rows, s_cols],
    geom[s_rows, s_cols],
    soil[s_rows, s_cols],
    lulc[s_rows, s_cols],
    rain[s_rows, s_cols]
])

y = zones[s_rows, s_cols].astype(int)

df_dataset = pd.DataFrame(X, columns=feature_names)
df_dataset["groundwater_zone"] = y
df_dataset.to_csv("outputs/tables/ml_training_sample_dataset.csv", index=False)
print(f"Created ML Training Dataset: {X.shape[0]} samples with 7 features.")

# 4. Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Train samples: {X_train.shape[0]} | Test samples: {X_test.shape[0]}")

# 5. Train Random Forest Model
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
print("Random Forest Training Complete!")

# 6. Model Evaluation
y_pred = rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy on Test Set: {accuracy * 100:.2f}%")

target_names = [
    "1: Very Low",
    "2: Low",
    "3: Moderate",
    "4: High",
    "5: Very High"
]

report_dict = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
df_report = pd.DataFrame(report_dict).transpose()
df_report.to_csv("outputs/tables/ml_classification_report.csv")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

# 7. Confusion Matrix Plot
fig, ax = plt.subplots(figsize=(8, 7), dpi=300)
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Very Low", "Low", "Moderate", "High", "Very High"])
disp.plot(cmap="Blues", ax=ax, values_format="d")
ax.set_title(f"Random Forest Confusion Matrix (Accuracy: {accuracy*100:.2f}%)\nGroundwater Potential Prediction - Villupuram",
             fontsize=12, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig("outputs/maps/10_ml_confusion_matrix.png", dpi=300)
plt.close()

# 8. Feature Importance Plot
importances = rf.feature_importances_
df_importance = pd.DataFrame({
    "Feature": [
        "Geomorphology/Lithology",
        "Slope (Degrees)",
        "Drainage Density",
        "Elevation (DEM)",
        "LULC",
        "Soil Texture",
        "Annual Rainfall"
    ],
    "Importance": [
        importances[3], # geom
        importances[1], # slope
        importances[2], # drain
        importances[0], # elev
        importances[5], # lulc
        importances[4], # soil
        importances[6]  # rain
    ]
}).sort_values(by="Importance", ascending=True)

df_importance.to_csv("outputs/tables/ml_feature_importance.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
bars = ax.barh(df_importance["Feature"], df_importance["Importance"] * 100, color="#1e88e5", edgecolor="black")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.5, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va='center', fontsize=10, fontweight='bold')

ax.set_xlabel("Relative Importance (%)", fontsize=11, fontweight='bold')
ax.set_title("Machine Learning Feature Importance (Random Forest)\nGroundwater Potential Prediction", fontsize=12, fontweight='bold', pad=10)
ax.set_xlim(0, max(df_importance["Importance"]*100) + 5)
ax.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("outputs/maps/11_ml_feature_importance.png", dpi=300)
plt.close()

# 9. Save Trained Model Bundle
model_bundle = {
    "model": rf,
    "feature_names": feature_names,
    "accuracy": accuracy,
    "target_names": target_names
}
joblib.dump(model_bundle, "outputs/models/groundwater_rf_model.joblib")
print("\nSuccessfully saved trained model to outputs/models/groundwater_rf_model.joblib!")
print("Saved evaluation plots: 10_ml_confusion_matrix.png, 11_ml_feature_importance.png")
print("=" * 60)
