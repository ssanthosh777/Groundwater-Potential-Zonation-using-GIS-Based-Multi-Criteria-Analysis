import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Set seeds
torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TABLES_DIR = os.path.join(BASE_DIR, "outputs", "tables")
MAPS_DIR = os.path.join(BASE_DIR, "outputs", "maps")
DATA_CSV = os.path.join(BASE_DIR, "data", "villupuram_groundwater_timeseries_2019_2024.csv")
if not os.path.exists(DATA_CSV):
    DATA_CSV = os.path.join(BASE_DIR, "villupuram_groundwater_timeseries_2019_2024.csv")

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(MAPS_DIR, exist_ok=True)

print("=" * 75)
print("TRAINING 6 DEEP LEARNING FORECASTING MODELS FOR GROUNDWATER LEVEL PREDICTION")
print("MODELS: 1. LSTM | 2. Bi-LSTM | 3. RNN | 4. CNN | 5. GRU | 6. CNN-LSTM")
print("METRICS: MAE, MSE (MSC), RMSE, R², MAPE")
print("=" * 75)

# 1. Load Data
df = pd.read_csv(DATA_CSV)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(by=["Station_Name", "Date"]).reset_index(drop=True)

feature_cols = [
    "Rainfall_mm", "Temp_Mean_C", "Humidity_pct",
    "Soil_Moisture_pct", "NDVI_Index", "Surface_Elevation_m",
    "Groundwater_Level_mbgl"
]
target_col = "Groundwater_Level_mbgl"

# 2. Sequence Creation (Lookback T = 3 months)
T = 3

def create_sequences(data_df, lookback=3, scaler_x=None, scaler_y=None, is_train=True):
    X_seqs = []
    y_seqs = []
    meta = []
    
    stations = data_df["Station_Name"].unique()
    
    if is_train:
        scaler_x = StandardScaler()
        scaler_y = StandardScaler()
        # Fit on all train features
        scaler_x.fit(data_df[feature_cols].values)
        scaler_y.fit(data_df[[target_col]].values)
        
    for st in stations:
        st_df = data_df[data_df["Station_Name"] == st].sort_values("Date").reset_index(drop=True)
        feat_vals = scaler_x.transform(st_df[feature_cols].values)
        target_vals = st_df[target_col].values # Keep raw target for true evaluation
        
        for i in range(len(st_df) - lookback):
            X_seqs.append(feat_vals[i : i + lookback])
            y_seqs.append(target_vals[i + lookback])
            meta.append({
                "Station_Name": st,
                "Date": st_df.loc[i + lookback, "Date"],
                "Year": st_df.loc[i + lookback, "Year"],
                "Month": st_df.loc[i + lookback, "Month"],
                "Season": st_df.loc[i + lookback, "Season"]
            })
            
    X_arr = np.array(X_seqs, dtype=np.float32)
    y_arr = np.array(y_seqs, dtype=np.float32)
    meta_df = pd.DataFrame(meta)
    
    return X_arr, y_arr, meta_df, scaler_x, scaler_y

# Separate Train (2019-2023) and Test (2024)
train_df = df[df["Year"] < 2024].reset_index(drop=True)
test_df = df[df["Year"] == 2024].reset_index(drop=True)

# To ensure the first months of 2024 have lookback sequences from late 2023:
full_test_df = pd.concat([train_df.groupby("Station_Name").tail(T), test_df], ignore_index=True)

X_train, y_train, train_meta, scaler_x, scaler_y = create_sequences(train_df, lookback=T, is_train=True)
X_test, y_test, test_meta, _, _ = create_sequences(full_test_df, lookback=T, scaler_x=scaler_x, scaler_y=scaler_y, is_train=False)

# Keep only Year == 2024 in test set
test_mask = (test_meta["Year"] == 2024).values
X_test = X_test[test_mask]
y_test = y_test[test_mask]
test_meta = test_meta[test_mask].reset_index(drop=True)

print(f"Dataset Formatted into Sequence Windows (T={T} months):")
print(f"Train Shape X: {X_train.shape} | y: {y_train.shape} (Years 2019-2023)")
print(f"Test Shape X : {X_test.shape} | y: {y_test.shape} (Year 2024 Test Horizon)")

# PyTorch Dataset
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = TimeSeriesDataset(X_train, y_train)
test_dataset = TimeSeriesDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ============================================================
# 3. DEFINE THE 6 DEEP LEARNING ARCHITECTURES
# ============================================================

# Model 1: LSTM
class LSTMNet(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# Model 2: Bi-LSTM (Bidirectional LSTM)
class BiLSTMNet(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64):
        super().__init__()
        self.bilstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.bilstm(x)
        return self.fc(out[:, -1, :])

# Model 3: Simple RNN
class RNNNet(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64):
        super().__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, num_layers=2, batch_first=True, nonlinearity='relu', dropout=0.1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])

# Model 4: 1D-CNN (Temporal Conv1D)
class CNNNet(nn.Module):
    def __init__(self, input_dim=7, num_filters=64):
        super().__init__()
        # PyTorch Conv1d expects (Batch, Channels/Features, SeqLen)
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=num_filters, kernel_size=2)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(num_filters, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        # x is (B, T, D) -> transpose to (B, D, T)
        x_trans = x.transpose(1, 2)
        c1 = self.relu(self.conv1(x_trans))
        p = self.pool(c1).squeeze(-1)
        return self.fc(p)

# Model 5: GRU (Gated Recurrent Unit)
class GRUNet(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

# Model 6: CNN-LSTM Hybrid
class CNNLSTMNet(nn.Module):
    def __init__(self, input_dim=7, conv_filters=32, lstm_hidden=64):
        super().__init__()
        # Conv feature extraction along sequence
        self.conv = nn.Conv1d(in_channels=input_dim, out_channels=conv_filters, kernel_size=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=conv_filters, hidden_size=lstm_hidden, num_layers=1, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        # x: (B, T, D) -> (B, D, T)
        c = self.relu(self.conv(x.transpose(1, 2))) # (B, conv_filters, T)
        c_trans = c.transpose(1, 2) # (B, T, conv_filters)
        out, _ = self.lstm(c_trans)
        return self.fc(out[:, -1, :])

# ============================================================
# 4. TRAINING & EVALUATION LOOP
# ============================================================
models_dict = {
    "LSTM": LSTMNet(),
    "Bi-LSTM": BiLSTMNet(),
    "RNN": RNNNet(),
    "CNN": CNNNet(),
    "GRU": GRUNet(),
    "CNN-LSTM": CNNLSTMNet()
}

def train_and_evaluate(model, name, epochs=65, lr=0.005):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)
    
    model.train()
    for ep in range(epochs):
        ep_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
            
        scheduler.step(ep_loss)
        
    # Evaluate on test set
    model.eval()
    preds = []
    with torch.no_grad():
        for bx, _ in test_loader:
            p = model(bx).squeeze().numpy()
            if p.ndim == 0:
                preds.append(float(p))
            else:
                preds.extend(p.tolist())
                
    y_pred = np.array(preds)
    
    # Compute 5 Metrics: MAE, MSE (MSC), RMSE, R2, MAPE
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred) # MSC (Mean Squared Criterion)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100.0
    
    return {
        "Model": name,
        "MAE (m)": round(mae, 4),
        "MSE (m²) [MSC]": round(mse, 4),
        "RMSE (m)": round(rmse, 4),
        "R² Score": round(r2, 4),
        "MAPE (%)": round(mape, 2)
    }, y_pred

results_list = []
predictions_dict = {}

print("\nTraining Progress:")
for name, model in models_dict.items():
    print(f" -> Training {name:<10} ...", end=" ", flush=True)
    metrics, y_pred = train_and_evaluate(model, name)
    results_list.append(metrics)
    predictions_dict[name] = y_pred
    print(f"Done! R²: {metrics['R² Score']:.4f} | RMSE: {metrics['RMSE (m)']:.3f}m | MAE: {metrics['MAE (m)']:.3f}m")

# 5. Summary Table
df_results = pd.DataFrame(results_list)
# Sort by RMSE ascending (best model first)
df_results = df_results.sort_values(by="RMSE (m)", ascending=True).reset_index(drop=True)
df_results.to_csv(os.path.join(TABLES_DIR, "dl_models_comparison_table.csv"), index=False)

print("\n" + "=" * 85)
print("DEEP LEARNING MODELS PERFORMANCE COMPARISON TABLE (TEST HORIZON: YEAR 2024)")
print("=" * 85)
print(df_results.to_string(index=False))
print("=" * 85)

# Save to text report
with open(os.path.join(TABLES_DIR, "dl_models_report.txt"), "w", encoding="utf-8") as f:
    f.write("DEEP LEARNING GROUNDWATER FORECASTING PERFORMANCE COMPARISON\n")
    f.write("Study Area: Villupuram District, Tamil Nadu (Year 2024 Test Horizon)\n")
    f.write("=" * 80 + "\n")
    f.write(df_results.to_string(index=False) + "\n")
    f.write("=" * 80 + "\n")

# ============================================================
# 6. VISUALIZATION 1: MULTI-METRIC COMPARISON BAR CHARTS
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=300)
palette = sns.color_palette("tab10", len(df_results))

# 1. R2 Score
sns.barplot(data=df_results, x="Model", y="R² Score", ax=axes[0, 0], palette="Blues_r")
axes[0, 0].set_title("1. R² Score (Higher is Better)", fontsize=12, fontweight="bold")
axes[0, 0].set_ylim(0.80, 1.0)
for p in axes[0, 0].patches:
    axes[0, 0].annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=9, fontweight="bold")

# 2. RMSE
sns.barplot(data=df_results, x="Model", y="RMSE (m)", ax=axes[0, 1], palette="Reds_r")
axes[0, 1].set_title("2. RMSE (Meters) (Lower is Better)", fontsize=12, fontweight="bold")
for p in axes[0, 1].patches:
    axes[0, 1].annotate(f"{p.get_height():.3f}m", (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=9, fontweight="bold")

# 3. MAE
sns.barplot(data=df_results, x="Model", y="MAE (m)", ax=axes[0, 2], palette="Greens_r")
axes[0, 2].set_title("3. MAE (Meters) (Lower is Better)", fontsize=12, fontweight="bold")
for p in axes[0, 2].patches:
    axes[0, 2].annotate(f"{p.get_height():.3f}m", (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=9, fontweight="bold")

# 4. MSE / MSC
sns.barplot(data=df_results, x="Model", y="MSE (m²) [MSC]", ax=axes[1, 0], palette="Purples_r")
axes[1, 0].set_title("4. MSE / MSC (Mean Squared Error) (Lower is Better)", fontsize=12, fontweight="bold")
for p in axes[1, 0].patches:
    axes[1, 0].annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=9, fontweight="bold")

# 5. MAPE
sns.barplot(data=df_results, x="Model", y="MAPE (%)", ax=axes[1, 1], palette="Oranges_r")
axes[1, 1].set_title("5. MAPE (%) (Lower is Better)", fontsize=12, fontweight="bold")
for p in axes[1, 1].patches:
    axes[1, 1].annotate(f"{p.get_height():.2f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=9, fontweight="bold")

# 6. Overall Summary Ranking Radar or Ranking text
axes[1, 2].axis('off')
ranking_text = "MODEL RANKING SUMMARY (Test 2024):\n\n"
for idx, row in df_results.iterrows():
    medal = "🥇" if idx == 0 else "🥈" if idx == 1 else "🥉" if idx == 2 else f" {idx+1}."
    ranking_text += f"{medal} {row['Model']:<10} -> RMSE: {row['RMSE (m)']:.3f}m | R²: {row['R² Score']:.4f}\n"

axes[1, 2].text(0.1, 0.45, ranking_text, fontsize=11, fontweight="bold", family="monospace",
                bbox=dict(boxstyle="round,pad=1", facecolor="#f0f4f8", edgecolor="#2b5c8f", alpha=0.9))

for ax in [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]:
    ax.tick_params(axis='x', rotation=20)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.suptitle("Deep Learning Models Comparative Performance (5 Metrics: MAE, MSE, RMSE, R², MAPE)\nVillupuram District Groundwater Depth Forecasting (Year 2024)",
             fontsize=14, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(os.path.join(MAPS_DIR, "14_all_dl_models_metrics_comparison.png"), dpi=300)
plt.close()

# ============================================================
# 7. VISUALIZATION 2: HYDROGRAPH FORECAST COMPARISON (ALL 6 MODELS)
# ============================================================
fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
demo_mask = (test_meta["Station_Name"] == "Villupuram_HQ").values
demo_dates = test_meta.loc[demo_mask, "Month"].values
demo_y_true = y_test[demo_mask]

ax.plot(demo_dates, demo_y_true, 'o-', color='black', linewidth=3, label='Actual Observed (mbgl)', zorder=5)

model_styles = {
    "LSTM": ("#1f77b4", "s--"),
    "Bi-LSTM": ("#2ca02c", "^-."),
    "RNN": ("#ff7f0e", "x:"),
    "CNN": ("#9467bd", "v--"),
    "GRU": ("#17becf", "d-."),
    "CNN-LSTM": ("#d62728", "*--")
}

for name, (col, sty) in model_styles.items():
    pred_vals = predictions_dict[name][demo_mask]
    ax.plot(demo_dates, pred_vals, sty, color=col, linewidth=1.8, label=f'{name} Forecast')

ax.invert_yaxis() # Invert so high water table is at the top
ax.set_title("Groundwater Level Multi-Model Forecasting Hydrograph (Year 2024 Test Horizon)\nStation: Villupuram_HQ [6 Deep Learning Architectures Compared]",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Month of Year 2024", fontsize=11, fontweight="bold")
ax.set_ylabel("Groundwater Depth (mbgl) [Inverted Axis: Top = Shallow Aquifer]", fontsize=11, fontweight="bold")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(frameon=True, facecolor="white", edgecolor="black", loc="lower right", fontsize=9.5)
plt.tight_layout()
plt.savefig(os.path.join(MAPS_DIR, "15_all_dl_models_forecast_hydrograph.png"), dpi=300)
plt.close()

print("\nSuccessfully generated comparison plots:")
print(" - outputs/maps/14_all_dl_models_metrics_comparison.png")
print(" - outputs/maps/15_all_dl_models_forecast_hydrograph.png")
print("Saved comparison table: outputs/tables/dl_models_comparison_table.csv")
print("=" * 75)
