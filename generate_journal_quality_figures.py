import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

# Ensure target directories exist
BASE_DIR = r"C:\Users\SANTHOSH\.gemini\antigravity\scratch\groundwater_villupuram"
MAPS_DIR = os.path.join(BASE_DIR, "outputs", "maps")
TABLES_DIR = os.path.join(BASE_DIR, "outputs", "tables")
BRAIN_DIR = r"C:\Users\SANTHOSH\.gemini\antigravity\brain\4634d2db-1e19-498b-b335-d7f348706ba3"

os.makedirs(MAPS_DIR, exist_ok=True)

# 1. Load Data
csv_path = os.path.join(TABLES_DIR, "dl_models_comparison_table.csv")
df = pd.read_csv(csv_path)

# Clean column names
df.columns = ["Model", "MAE", "MSE", "RMSE", "R2", "MAPE"]

print("Loaded Model Comparison Data:")
print(df)

# Publication styling settings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.1

# Journal Model Color Palette (Distinct, accessible, scientific)
model_colors = {
    "Bi-LSTM": "#1a9850",    # Deep Green (Best)
    "LSTM": "#2b83ba",       # Steel Blue
    "GRU": "#5e4fa2",        # Royal Indigo
    "CNN-LSTM": "#fdae61",   # Amber Orange
    "CNN": "#e66101",        # Rust Bronze
    "RNN": "#d7191c"         # Crimson
}

models = df["Model"].tolist()
colors = [model_colors[m] for m in models]

# Create Figure: 2 rows x 3 columns
# High-DPI Publication layout (450 DPI)
fig = plt.figure(figsize=(18, 11), dpi=450)
gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.26)

# Helper function to style each subplot with journal aesthetics
def format_subplot(ax, title, ylabel, ylim=None, panel_label="(a)"):
    ax.set_title(title, fontsize=12.5, fontweight='bold', pad=12, color='#111111')
    ax.set_ylabel(ylabel, fontsize=11, fontweight='bold', color='#222222')
    if ylim:
        ax.set_ylim(ylim)
    ax.grid(axis='y', linestyle='--', alpha=0.45, color='#888888', zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', rotation=15, labelsize=9.5)
    ax.tick_params(axis='y', labelsize=9.5)
    
    # Top-left sub-panel journal label e.g., (a), (b)
    ax.text(-0.14, 1.06, panel_label, transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top', ha='right', color='#000000')
    
    # Clean spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# -------------------------------------------------------------
# Panel (a): R² Score (Higher is Better)
# -------------------------------------------------------------
ax1 = fig.add_subplot(gs[0, 0])
bars1 = ax1.bar(models, df["R2"], color=colors, width=0.55, edgecolor='black', linewidth=1.1, zorder=3)
format_subplot(ax1, "Coefficient of Determination (R² Score)", "R² Score (Higher is Better)", ylim=(0.85, 1.015), panel_label="(a)")

for bar in bars1:
    h = bar.get_height()
    ax1.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2., h + 0.005),
                 ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#111111')

# Add 'Ideal = 1.0' dashed line
ax1.axhline(1.0, color='#666666', linestyle=':', linewidth=1.2, alpha=0.8, zorder=2)
ax1.text(0.02, 0.94, "Ideal R² = 1.0", transform=ax1.transAxes, fontsize=8.5, fontstyle='italic', color='#555555')

# -------------------------------------------------------------
# Panel (b): Root Mean Squared Error (RMSE) (Lower is Better)
# -------------------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
bars2 = ax2.bar(models, df["RMSE"], color=colors, width=0.55, edgecolor='black', linewidth=1.1, zorder=3)
format_subplot(ax2, "Root Mean Squared Error (RMSE)", "RMSE (Meters) [Lower is Better]", ylim=(0.0, 0.88), panel_label="(b)")

for bar in bars2:
    h = bar.get_height()
    ax2.annotate(f"{h:.4f} m", (bar.get_x() + bar.get_width() / 2., h + 0.015),
                 ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#111111')

# Highlight Best with Star
best_x = bars2[0].get_x() + bars2[0].get_width() / 2.
ax2.scatter(best_x, df["RMSE"].min() + 0.06, marker='*', s=120, color='#ffd700', edgecolor='black', zorder=5)

# -------------------------------------------------------------
# Panel (c): Mean Absolute Error (MAE) (Lower is Better)
# -------------------------------------------------------------
ax3 = fig.add_subplot(gs[0, 2])
bars3 = ax3.bar(models, df["MAE"], color=colors, width=0.55, edgecolor='black', linewidth=1.1, zorder=3)
format_subplot(ax3, "Mean Absolute Error (MAE)", "MAE (Meters) [Lower is Better]", ylim=(0.0, 0.68), panel_label="(c)")

for bar in bars3:
    h = bar.get_height()
    ax3.annotate(f"{h:.4f} m", (bar.get_x() + bar.get_width() / 2., h + 0.012),
                 ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#111111')

# -------------------------------------------------------------
# Panel (d): Mean Squared Error / Criterion (MSE) (Lower is Better)
# -------------------------------------------------------------
ax4 = fig.add_subplot(gs[1, 0])
bars4 = ax4.bar(models, df["MSE"], color=colors, width=0.55, edgecolor='black', linewidth=1.1, zorder=3)
format_subplot(ax4, "Mean Squared Error / Criterion (MSE)", "MSE (m²) [Lower is Better]", ylim=(0.0, 0.65), panel_label="(d)")

for bar in bars4:
    h = bar.get_height()
    ax4.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2., h + 0.012),
                 ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#111111')

# -------------------------------------------------------------
# Panel (e): Mean Absolute Percentage Error (MAPE) (Lower is Better)
# -------------------------------------------------------------
ax5 = fig.add_subplot(gs[1, 1])
bars5 = ax5.bar(models, df["MAPE"], color=colors, width=0.55, edgecolor='black', linewidth=1.1, zorder=3)
format_subplot(ax5, "Mean Absolute Percentage Error (MAPE)", "MAPE (%) [Lower is Better]", ylim=(0.0, 10.5), panel_label="(e)")

for bar in bars5:
    h = bar.get_height()
    ax5.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2., h + 0.2),
                 ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#111111')

# -------------------------------------------------------------
# Panel (f): Radar / Spider Multi-Criteria Synthesis Chart
# -------------------------------------------------------------
# Radar comparison of top 4 architectures + Baseline RNN across normalized dimensions
ax6 = fig.add_subplot(gs[1, 2], polar=True)

# Normalize metrics to 0-1 score where 1.0 is optimal
categories = ['Accuracy (R²)', 'Inverted RMSE', 'Inverted MAE', 'Inverted MSE', 'Inverted MAPE']
N = len(categories)

# Function to compute normalized composite scores
def get_norm_scores(row):
    r2_norm = (row["R2"] - 0.98) / (1.0 - 0.98) # scale 0.98 to 1.0
    rmse_norm = 1.0 - (row["RMSE"] - df["RMSE"].min()) / (df["RMSE"].max() - df["RMSE"].min() + 1e-6)
    mae_norm = 1.0 - (row["MAE"] - df["MAE"].min()) / (df["MAE"].max() - df["MAE"].min() + 1e-6)
    mse_norm = 1.0 - (row["MSE"] - df["MSE"].min()) / (df["MSE"].max() - df["MSE"].min() + 1e-6)
    mape_norm = 1.0 - (row["MAPE"] - df["MAPE"].min()) / (df["MAPE"].max() - df["MAPE"].min() + 1e-6)
    vals = [r2_norm, rmse_norm, mae_norm, mse_norm, mape_norm]
    return vals + [vals[0]] # close loop

angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

# Plot top models on radar
radar_models = ["Bi-LSTM", "LSTM", "GRU", "RNN"]
radar_linestyles = ['-', '--', '-.', ':']

for m_name, l_style in zip(radar_models, radar_linestyles):
    row_data = df[df["Model"] == m_name].iloc[0]
    scores = get_norm_scores(row_data)
    ax6.plot(angles, scores, linewidth=1.8, linestyle=l_style, label=m_name, color=model_colors[m_name])
    ax6.fill(angles, scores, color=model_colors[m_name], alpha=0.08)

ax6.set_theta_offset(np.pi / 2)
ax6.set_theta_direction(-1)
ax6.set_xticks(angles[:-1])
ax6.set_xticklabels(categories, fontsize=8.5, fontweight='bold')
ax6.set_rlabel_position(0)
ax6.set_yticks([0.25, 0.50, 0.75, 1.0])
ax6.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.5, color="gray")
ax6.set_ylim(0, 1.05)
ax6.grid(True, linestyle=':', alpha=0.6)
ax6.set_title("Synthesis Radar: Multi-Criteria Profile", fontsize=12.5, fontweight='bold', pad=18)
ax6.legend(loc='upper right', bbox_to_anchor=(1.32, 1.15), fontsize=8.5, frameon=True, edgecolor='#cccccc')

# Panel (f) label
ax6.text(-0.25, 1.15, "(f)", transform=ax6.transAxes,
         fontsize=14, fontweight='bold', va='top', ha='right', color='#000000')

# Main Title & Subtitle for Journal Paper
plt.suptitle("Comparative Evaluation of 6 Deep Learning Architectures for Groundwater Depth Forecasting\n"
             "Villupuram District, Tamil Nadu — Test Horizon: Year 2024 (Evaluation across 5 Metrics)",
             fontsize=15, fontweight='bold', y=0.98, color='#0a192f')

# -------------------------------------------------------------
# Save in Multiple Publication Formats
# -------------------------------------------------------------
out_png_450 = os.path.join(MAPS_DIR, "journal_metric_comparison_450dpi.png")
out_png_original = os.path.join(MAPS_DIR, "14_all_dl_models_metrics_comparison.png")
out_pdf_vector = os.path.join(MAPS_DIR, "journal_metric_comparison_vector.pdf")
out_tiff_pub = os.path.join(MAPS_DIR, "journal_metric_comparison_400dpi.tiff")

# 1. 450 DPI PNG
plt.savefig(out_png_450, dpi=450, bbox_inches='tight')
# 2. Overwrite standard comparison map with journal quality version
plt.savefig(out_png_original, dpi=450, bbox_inches='tight')
# 3. Vector PDF (Infinite scalable resolution for LaTeX/Elsevier manuscripts)
plt.savefig(out_pdf_vector, format='pdf', bbox_inches='tight')
# 4. 400 DPI TIFF (Standard journal submission specification)
plt.savefig(out_tiff_pub, dpi=400, format='tiff', bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})

plt.close()

# Copy to brain artifact directory as well
import shutil
shutil.copy(out_png_450, os.path.join(BRAIN_DIR, "journal_metric_comparison_450dpi.png"))
shutil.copy(out_png_original, os.path.join(BRAIN_DIR, "14_all_dl_models_metrics_comparison.png"))
shutil.copy(out_pdf_vector, os.path.join(BRAIN_DIR, "journal_metric_comparison_vector.pdf"))
shutil.copy(out_tiff_pub, os.path.join(BRAIN_DIR, "journal_metric_comparison_400dpi.tiff"))

print("=" * 80)
print("SUCCESSFULLY GENERATED JOURNAL-LEVEL COMPARISON CHARTS (DPI > 350):")
print(f"1. Ultra-High Resolution PNG (450 DPI): {out_png_450}")
print(f"2. Updated Main PNG (450 DPI):          {out_png_original}")
print(f"3. Vector PDF (Lossless Resolution):    {out_pdf_vector}")
print(f"4. Publication TIFF (400 DPI LZW):      {out_tiff_pub}")
print("=" * 80)
