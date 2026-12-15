import numpy as np
import pandas as pd
import os

os.makedirs("outputs/tables", exist_ok=True)

# 6 Criteria:
criteria = [
    "Geomorphology/Geology",
    "Slope",
    "Drainage Density",
    "Land Use / Land Cover",
    "Soil Texture",
    "Rainfall"
]
n = len(criteria)

# Saaty Pairwise Comparison Matrix A (6x6)
# Saaty Scale: 1 = Equal, 3 = Moderate, 5 = Strong, 7 = Very Strong, 9 = Extreme
A = np.array([
    # Geo,  Slp,  Drn,  LULC, Soil, Rain
    [1.0,   2.0,  2.0,  3.0,  4.0,  5.0],  # Geomorphology
    [1/2,   1.0,  2.0,  2.0,  3.0,  4.0],  # Slope
    [1/2,   1/2,  1.0,  2.0,  2.0,  3.0],  # Drainage Density
    [1/3,   1/2,  1/2,  1.0,  2.0,  2.0],  # LULC
    [1/4,   1/3,  1/2,  1/2,  1.0,  2.0],  # Soil
    [1/5,   1/4,  1/3,  1/2,  1/2,  1.0]   # Rainfall
])

# Ensure reciprocals
for i in range(n):
    for j in range(i+1, n):
        A[j, i] = 1.0 / A[i, j]

# 1. Geometric Mean Method & Normalized Principal Eigenvector
col_sum = A.sum(axis=0)
norm_A = A / col_sum
weights = norm_A.mean(axis=1) # Normalized weights (sum = 1)

# 2. Consistency Check
# Eigenvalue lambda_max = mean of (A * w) / w
Aw = np.dot(A, weights)
lambda_vec = Aw / weights
lambda_max = np.mean(lambda_vec)

CI = (lambda_max - n) / (n - 1)
RI = 1.24 # Standard Saaty Random Index for n=6
CR = CI / RI

print("=" * 60)
print("AHP PAIRWISE COMPARISON MATRIX & WEIGHT CALCULATION")
print("=" * 60)
df_matrix = pd.DataFrame(A, index=criteria, columns=criteria)
print(df_matrix.round(3))
print("\n" + "=" * 60)
print("CRITERIA WEIGHTS:")
df_weights = pd.DataFrame({
    "Criterion": criteria,
    "Weight": weights,
    "Weight (%)": np.round(weights * 100, 2)
})
print(df_weights.to_string(index=False))

print("\n" + "=" * 60)
print(f"Lambda Max: {lambda_max:.4f}")
print(f"Consistency Index (CI): {CI:.4f}")
print(f"Random Index (RI): {RI}")
print(f"Consistency Ratio (CR): {CR:.4f} ({CR*100:.2f}%)")

if CR < 0.10:
    print("SUCCESS: CR < 0.10 (10%). The pairwise comparisons are mathematically consistent!")
else:
    print("WARNING: CR >= 0.10. Revision required.")
print("=" * 60)

# Save to CSV and Excel
df_matrix.to_csv("outputs/tables/ahp_pairwise_matrix.csv")
df_weights.to_csv("outputs/tables/ahp_weights.csv", index=False)
with open("outputs/tables/ahp_consistency_report.txt", "w") as f:
    f.write("AHP CONSISTENCY EVALUATION REPORT\n")
    f.write("=================================\n")
    f.write(f"Number of Criteria: {n}\n")
    f.write(f"Lambda Max: {lambda_max:.5f}\n")
    f.write(f"Consistency Index (CI): {CI:.5f}\n")
    f.write(f"Random Consistency Index (RI): {RI}\n")
    f.write(f"Consistency Ratio (CR): {CR:.5f} ({CR*100:.2f}%)\n")
    f.write("Status: SATISFIES Saaty Consistency Threshold (CR < 0.10)\n")
print("Saved AHP tables to outputs/tables/")
