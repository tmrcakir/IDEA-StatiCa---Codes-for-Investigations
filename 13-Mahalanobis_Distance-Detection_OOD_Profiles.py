import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import time
import pickle
import zlib
import math
import re

from torch.utils.data import DataLoader
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


from matplotlib.lines import Line2D
from collections import defaultdict
from copy import deepcopy
from scipy.optimize import minimize
from pathlib import Path
from Similitude import similitude
import Helper

from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2
from matplotlib.patches import Ellipse
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, classification_report
from sklearn.decomposition import PCA


# -----------
# Data
# -----------

df_balanced_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\11-Detection_HE_Profiles\data\df_hea_heb_ipe.csv")
df_balanced = pd.read_csv(df_balanced_path)


# IPE Highlighting
# Create profile group
df_balanced["profile_group"] = df_balanced["Profile_y"].str.extract(r'^(HEA|HEB|IPE)')

# Split data
df_ipe = df_balanced[df_balanced["profile_group"] == "IPE"]
df_hea = df_balanced[df_balanced["profile_group"] == "HEA"]
df_heb = df_balanced[df_balanced["profile_group"] == "HEB"]


def profile_family(profile):
    p = str(profile).upper()
    if p.startswith("IPE"):
        return "IPE"
    elif p.startswith("HEA"):
        return "HEA"
    elif p.startswith("HEB"):
        return "HEB"
    else:
        return "Other"

df_balanced["family_x"] = df_balanced["Profile_x"].apply(profile_family)
df_balanced["family_y"] = df_balanced["Profile_y"].apply(profile_family)


df_balanced["b_h_x"] = df_balanced["b_x"] / df_balanced["h_x"]
df_balanced["tf_tw_x"] = df_balanced["tf_x"] / df_balanced["tw_x"]


# -----------
# Prediction
# -----------

target = ["target"]

features = [ "A_x", "Iy_x", "Wely_x", "Wply_x", "fy_x", # "Profile x",
            "A_y", "Iy_y", "Wely_y", "Wply_y", "fy_y", # "Profile y",
            "Gamma", "Offset",
            "h_wid", "b_wid", "d_wid", "t_fwid", "t_wwid", 
            "t_stiffc", # "t_stiffb", 
            "V_contribution", "M_contribution"]

df_balanced_scaled = similitude(df_balanced.copy())
df_balanced_scaled.index = df_balanced.index

model_path =  Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\07-OOD_Detection\balanced_data")
ensemble_path = model_path / "ensemble_for_whole_balanceddata.pth"

# Separate the target and features
X = df_balanced_scaled[features]
y = df_balanced_scaled[target].to_numpy().reshape(-1, 1)

# Load models
ensemble_models, X_scaler = Helper.load_ensemble(pth_path=ensemble_path, input_size=X.shape[1], dropout_p=0.0, device="cpu")
X_scaled = X_scaler.transform(X)
X_test_ensemble = torch.from_numpy(X_scaled).float().to("cpu")

y_preds_mean, y_preds_std, predictions = Helper.ensemble_predict(ensemble_models, X_test_ensemble)

y_true = y.flatten()

error = y_preds_mean - y_true
relative_error = error / (y_true)
error_percentage = relative_error * 100
abs_error_percentage = abs(error_percentage)

df_balanced["true_target"] = y_true
df_balanced["pred_target"] = y_preds_mean
df_balanced["std"] = y_preds_std 
df_balanced["abs_error_percentage"] = abs_error_percentage
df_balanced["cov"] = y_preds_std / y_preds_mean * 100

# -------------------
# Error - based Plot
# -------------------

raw_sizes = abs_error_percentage * 15
min_size = 12
sizes = np.maximum(raw_sizes, min_size)

plt.figure(figsize=(18, 15))
sc = plt.scatter(df_balanced["true_target"], (df_balanced["A_x"] + df_balanced["A_y"]) / 2, c=abs_error_percentage, cmap="viridis", s=sizes, alpha=0.8)
plt.xlabel("Target", fontsize=16)
plt.ylabel(r"$\frac{A_x + A_y}{2}$", fontsize=16)
cbar = plt.colorbar(sc)
cbar.set_label("Error (%)", fontsize=18)
plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 8))
ax = sns.scatterplot(data=df_balanced, x="b_h_x", y="tf_tw_x", hue="family_x", size="abs_error_percentage", sizes=(20, 250), alpha=0.7, linewidth=0, edgecolor="black", legend=False)

legend_elements = [Line2D([0], [0], marker='o', color='w', label='HEA', markerfacecolor='C0', markersize=10),
                   Line2D([0], [0], marker='o', color='w', label='HEB', markerfacecolor='C1', markersize=10),
                   Line2D([0], [0], marker='o', color='w', label='IPE', markerfacecolor='C2', markersize=10)]

ax.legend(handles=legend_elements, title="Profile family", loc="upper right")
plt.xlabel("Flange Width Ratio b/h")
plt.ylabel("Flange Thickness Ratio tf/tw")
plt.grid(True)
plt.show()

# -------------------------
# Mahalnobis Distance Metohd
# -------------------------
# -----------------------------
# 1. Define ID / OOD combinations
# -----------------------------
ID_COMBINATIONS = [
    "HEA-HEA",
    "HEA-HEB",
    "HEB-HEA",
    "HEB-HEB",
]

OOD_COMBINATIONS = [
    "HEB-IPE",
    "IPE-IPE",
]

# -----------------------------
# Feature sets / approaches
# -----------------------------

FEATURES: list[str] = [
"h_x","b_x","tw_x","tf_x","A_x","Av_x","Iy_x","Wely_x","Wply_x",
"fy_x","tau_x","Vpl_x","Mpl_x", # "Steel grade_x",
"h_y","b_y","tw_y","tf_y","A_y","Av_y","Iy_y","Wely_y","Wply_y", # "Profile_y",
"fy_y","tau_y","Vpl_y","Mpl_y", # "Steel grade_y",
"Gamma","t_stiffc","h_wid","b_wid","d_wid","t_fwid","t_wwid","t_stiffb","Offset",
# "V_contribution", "M_contribution",
]

approaches = {"All features": FEATURES,}

# -----------------------------
# Labels
# -----------------------------
df_balanced["is_ood"] = (df_balanced["combination"].isin(OOD_COMBINATIONS).astype(int))

id_mask = df_balanced["is_ood"].to_numpy() == 0
y_true_ood = df_balanced["is_ood"].to_numpy()

# -----------------------------
# Function for one approach
# -----------------------------
def run_mahalanobis(df, features, approach_name):
    X = df[features].copy()

    # Normalize using only ID samples
    scaler = StandardScaler()
    X_id_scaled = scaler.fit_transform(X.loc[id_mask])
    X_all_scaled = scaler.transform(X)

    # Fit Mahalanobis reference on ID only
    mu = X_id_scaled.mean(axis=0)
    cov_mat = np.cov(X_id_scaled.T)
    inv_cov = np.linalg.pinv(cov_mat)

    # Scores
    diff = X_all_scaled - mu
    mahal_scores = np.sqrt(np.maximum(0.0, np.sum((diff @ inv_cov) * diff, axis=1)))

    # AUROC and threshold
    auroc = roc_auc_score(y_true_ood, mahal_scores)
    fpr, tpr, thresholds = roc_curve(y_true_ood, mahal_scores)

    best_idx = np.argmax(tpr - fpr)
    best_threshold = thresholds[best_idx]

    pred_ood = (mahal_scores >= best_threshold).astype(int)

    cm = confusion_matrix(y_true_ood, pred_ood)
    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp

    category = np.full(len(df), "TN", dtype=object)
    category[(y_true_ood == 1) & (pred_ood == 1)] = "TP"
    category[(y_true_ood == 1) & (pred_ood == 0)] = "FN"
    category[(y_true_ood == 0) & (pred_ood == 1)] = "FP"

    results = {
        "name": approach_name,
        "features": features,
        "scores": mahal_scores,
        "auroc": auroc,
        "threshold": best_threshold,
        "pred_ood": pred_ood,
        "category": category,
        "cm": cm,
        "counts": {"TN": tn, "TP": tp, "FN": fn, "FP": fp},
        "percentages": {"TN": 100 * tn / total, "TP": 100 * tp / total, "FN": 100 * fn / total, "FP": 100 * fp / total}}
    return results


# -----------------------------
# Run all approaches
# -----------------------------
all_results = []

for name, features in approaches.items():
    result = run_mahalanobis(df_balanced, features, name)
    all_results.append(result)

    print("\n" + "=" * 60)
    print(name)
    print(f"Features: {features}")
    print(f"Mahalanobis AUROC = {result['auroc']:.3f}")
    print(f"Best threshold = {result['threshold']:.3f}")
    print("Confusion matrix:")
    print(result["cm"])
    print(classification_report(y_true_ood, result["pred_ood"], target_names=["ID", "OOD"]))



# -----------------------------
# Plot all approaches together
# -----------------------------

n_approaches = len(all_results)

fig, axes = plt.subplots(2, n_approaches, figsize=(8 * n_approaches, 10), squeeze=False)

for col, result in enumerate(all_results):

    scores = result["scores"]
    threshold = result["threshold"]
    auroc = result["auroc"]
    name = result["name"]
    category = result["category"]

    # =====================================================
    # FIRST ROW -> HISTOGRAM
    # =====================================================

    ax = axes[0, col]

    mahal_id = scores[y_true_ood == 0]
    mahal_ood = scores[y_true_ood == 1]

    ax.hist(mahal_id, bins=80, density=True, alpha=0.55, label="HEA/HEB combinations - ID")

    ax.hist(mahal_ood, bins=80, density=True, alpha=0.55, label="IPE combinations - OOD")
    ax.axvline( threshold, linestyle="--", linewidth=2, label=f"Threshold = {threshold:.3f}")

    ax.set_xlabel("Mahalanobis distance [-]")
    ax.set_ylabel("Density")
    ax.set_title(f"Profile Features\nAUROC = {auroc:.3f}")
    ax.legend()
    ax.grid(True)

    # =====================================================
    # SECOND ROW -> SCATTER
    # =====================================================

    ax = axes[1, col]
    categories = ["TN", "TP", "FN", "FP"]

    for cat in categories:
        mask = category == cat

        count = result["counts"][cat]
        pct = result["percentages"][cat]

        ax.scatter(df_balanced.index[mask], scores[mask], label=f"{cat}: {count:,} ({pct:.2f}%)", alpha=0.7, s=30)

    ax.axhline(threshold, linestyle="--", linewidth=2, label=f"Threshold = {threshold:.3f}")
    
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Mahalanobis distance [-]")
    ax.set_title("Profile Features")
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.show()


