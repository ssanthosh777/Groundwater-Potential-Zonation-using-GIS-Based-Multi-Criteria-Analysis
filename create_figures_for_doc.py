import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = r"C:\Users\SANTHOSH\.gemini\antigravity\scratch\groundwater_villupuram"
MAPS_DIR = os.path.join(BASE_DIR, "outputs", "maps")
os.makedirs(MAPS_DIR, exist_ok=True)

# 1. Generate Fig. 1: Workflow diagram matching the sample paper layout
fig, ax = plt.subplots(figsize=(7, 7.5), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 11)
ax.axis('off')

# Style helper
box_kw = dict(boxstyle="square,pad=0.5", fc="#e6f2ff", ec="#0d6efd", lw=1.5)
sub_kw = dict(boxstyle="square,pad=0.3", fc="#f8f9fa", ec="#6c757d", lw=1)
best_kw = dict(boxstyle="square,pad=0.4", fc="#d1e7dd", ec="#198754", lw=1.5)

# Boxes
ax.text(5, 10.2, "Groundwater Dataset\n(2019 - 2024 Telemetry)", ha='center', va='center', fontsize=9.5, fontweight='bold', bbox=box_kw)
ax.annotate('', xy=(5, 9.3), xytext=(5, 9.8), arrowprops=dict(arrowstyle="->", lw=1.5))

ax.text(5, 8.9, "Data Preprocessing &\nSequence Windowing (T = 3)", ha='center', va='center', fontsize=9.5, fontweight='bold', bbox=box_kw)
ax.annotate('', xy=(5, 8.0), xytext=(5, 8.5), arrowprops=dict(arrowstyle="->", lw=1.5))

ax.text(5, 7.6, "Data Split-up (Train 2019-2023 / Test 2024)", ha='center', va='center', fontsize=9.5, fontweight='bold', bbox=box_kw)

# Split branches
ax.plot([3, 7], [7.1, 7.1], color='black', lw=1.2)
ax.plot([3, 3], [7.1, 6.7], color='black', lw=1.2)
ax.plot([7, 7], [7.1, 6.7], color='black', lw=1.2)

ax.text(3, 6.4, "Training Data\n(456 Sequences)", ha='center', va='center', fontsize=8.5, bbox=sub_kw)
ax.text(7, 6.4, "Test Horizon Data\n(96 Sequences, 2024)", ha='center', va='center', fontsize=8.5, bbox=sub_kw)

# Down to models
ax.annotate('', xy=(3, 5.2), xytext=(3, 5.9), arrowprops=dict(arrowstyle="->", lw=1.2))
ax.annotate('', xy=(7, 4.2), xytext=(7, 5.9), arrowprops=dict(arrowstyle="->", lw=1.2))

# Models Grid Box
models_box = patches.Rectangle((1.0, 2.5), 4.0, 2.6, fill=True, fc="#f0f4f8", ec="#0d6efd", lw=1.5)
ax.add_patch(models_box)
ax.text(3, 4.8, "Deep Learning Models", ha='center', va='center', fontsize=9, fontweight='bold', color="#0d6efd")

# Sub-models
m_names = [["LSTM", "Bi-LSTM"], ["RNN", "CNN"], ["GRU", "CNN-LSTM"]]
for r in range(3):
    for c in range(2):
        bx = 1.3 + c * 1.8
        by = 4.2 - r * 0.65
        ax.text(bx + 0.7, by, m_names[r][c], ha='center', va='center', fontsize=8, fontweight='bold',
                bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="#333333", lw=1))

# Performance Analysis Box
ax.text(3, 1.4, "Performance Analysis\n(MAE, MSE, RMSE, R², MAPE)", ha='center', va='center', fontsize=8.5, fontweight='bold', bbox=box_kw)
ax.annotate('', xy=(3, 1.9), xytext=(3, 2.5), arrowprops=dict(arrowstyle="->", lw=1.2))

# Best Model
ax.text(7, 3.7, "Prediction &\nDeployment\n(Interactive App)", ha='center', va='center', fontsize=8.5, fontweight='bold', bbox=box_kw)

ax.text(7, 1.4, "Best Model: Bi-LSTM\n(R²: 0.9952, RMSE: 0.428m)", ha='center', va='center', fontsize=8.5, fontweight='bold', bbox=best_kw)
ax.annotate('', xy=(7, 2.1), xytext=(7, 3.0), arrowprops=dict(arrowstyle="->", lw=1.2))
ax.annotate('', xy=(5.0, 1.4), xytext=(5.7, 1.4), arrowprops=dict(arrowstyle="<-", lw=1.2))

plt.tight_layout()
fig_path = os.path.join(MAPS_DIR, "fig1_workflow_diagram.png")
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()
print("Saved:", fig_path)
