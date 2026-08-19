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
import Helper

from matplotlib.lines import Line2D
from collections import defaultdict
from copy import deepcopy
from scipy.optimize import minimize
from pathlib import Path
from Similitude import similitude
import random
from itertools import combinations
from math import comb
from kfold import preprocess_data_regression, ConnectionDataset, get_feature_names


# -----------
# Data
# -----------

df_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\12-MCD_Boosted_DE-Method\data\Knee_Connection_Output_red.csv")
df = pd.read_csv(df_path)

#=========================================================================================================================
# --------------------------------------------------- Main Script --------------------------------------------------------
#=========================================================================================================================

target = ["target"]

features = [ "A_x", "Iy_x", "Wely_x", "Wply_x", "fy_x", # "Profile x",
            "A_y", "Iy_y", "Wely_y", "Wply_y", "fy_y", # "Profile y",
            "Gamma", "Offset",
            "h_wid", "b_wid", "d_wid", "t_fwid", "t_wwid", 
            "t_stiffc", # "t_stiffb", 
            "V_contribution", "M_contribution"]


df_scaled = similitude(df.copy())
df_scaled.index = df.index

model_path =  Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\12-MCD_Boosted_DE-Method\data\alldata_training")
ensemble_path = model_path / "EM_kfold_alldata_p0.002.pth"

# Separate the target and features
X = df_scaled[features]
y = df_scaled[target].to_numpy().reshape(-1, 1)

fold_ensembles, checkpoint = Helper.load_kfold_ensembles(ensemble_path, device="cpu")
all_fold_means = []

for fold_data in fold_ensembles:
    models = fold_data["models"]
    scaler = fold_data["scaler"]

    X_scaled = scaler.transform(X)
    X_tensor = torch.from_numpy(X_scaled).float().to("cpu")

    y_mean, y_std, all_preds = Helper.ensemble_predict(models, X_tensor)
    all_fold_means.append(y_mean)

all_fold_means = np.vstack(all_fold_means)
final_mean = all_fold_means.mean(axis=0)
final_std = all_fold_means.std(axis=0)
y_true = y.flatten()

error = final_mean - y_true
relative_error = error / (y_true)
error_percentage = relative_error * 100
abs_error_percentage = abs(error_percentage)

df["true_target"] = y_true
df["pred_target"] = final_mean
df["std"] = final_std 
df["abs_error_percentage"] = abs_error_percentage
df["cov"] = final_std / final_mean * 100

#===================================
# ----- Resistance Prediction ------
#===================================

# random_row = df.sample(n=1)
random_row = df.loc[[202013]].copy()
base_profile = random_row.copy()
base_profile_scaled = similitude(random_row.copy())

n_prediction= 20
feature_names = features

all_fold_curves = []
all_fold_mean_targets = []
all_fold_model_preds = []

for fold_data in fold_ensembles:
    fold = fold_data["fold"]
    ensemble_models = fold_data["models"]
    x_norm = fold_data["scaler"]

    M_Rd_fold, V_Rd_fold, targets_fold, mean_fold, std_fold, preds_fold, M_cont, V_cont = Helper.get_MV_interaction_prediction_EM(
        base_profile, base_profile_scaled, ensemble_models, x_norm, feature_names,  n_predictions=n_prediction, device="cpu")

    all_fold_curves.append({
        "fold": fold,
        "M_Rd_pred": M_Rd_fold,
        "V_Rd_pred": V_Rd_fold,
        "targets": targets_fold,
        "mean": mean_fold,
        "std": std_fold,
        "preds": preds_fold
    })

    all_fold_mean_targets.append(mean_fold)
    all_fold_model_preds.append(preds_fold)
    
all_model_targets = np.vstack(all_fold_model_preds)

mean_conn = all_model_targets.mean(axis=0)
std_conn = all_model_targets.std(axis=0)

Mpl_y = float(base_profile["Mpl_y"].iloc[0])
Vpl_y = float(base_profile["Vpl_y"].iloc[0])

M_Rd_pred = mean_conn * Mpl_y * M_cont
V_Rd_pred = mean_conn * Vpl_y * V_cont


FEATURES: list[str] = [
"h_x","b_x","tw_x","tf_x","A_x","Av_x","Iy_x","Wely_x","Wply_x",
"Steel grade_x","fy_x","tau_x","Vpl_x","Mpl_x",
"Profile_y","h_y","b_y","tw_y","tf_y","A_y","Av_y","Iy_y","Wely_y","Wply_y",
"Steel grade_y","fy_y","tau_y","Vpl_y","Mpl_y",
"Gamma","t_stiffc","h_wid","b_wid","d_wid","t_fwid","t_wwid","t_stiffb","Offset",
]

base_values = base_profile.iloc[0][FEATURES]
base_values_scaled = base_profile_scaled.iloc[0][FEATURES]
mask_percent_data = (df[FEATURES].eq(base_values, axis="columns").all(axis=1))
mask_percent_data_scaled = (df_scaled[FEATURES].eq(base_values_scaled, axis="columns").all(axis=1))

# Ideastatica_exact_matches = df_full.loc[mask_idea_data].copy()
df_percent_exact_matches = df.loc[mask_percent_data].copy()
df_percent_scaled_exact_matches = df_scaled.loc[mask_percent_data_scaled].copy()


plt.figure(figsize=(8,8))

for curve in all_fold_curves:
    plt.plot(curve["M_Rd_pred"], curve["V_Rd_pred"], linestyle="--", linewidth=1, alpha=0.4, marker="o", markersize=2, markeredgecolor="black", label=f"Fold {curve['fold']}")

plt.plot(M_Rd_pred, V_Rd_pred, color="grey", linestyle="--", linewidth=2, marker="o", markersize=5, markerfacecolor="grey", markeredgecolor="black", zorder=2, label="Mean K-Fold Prediction")
plt.scatter(df_percent_exact_matches["M_Rd"], df_percent_exact_matches["V_Rd"], s=40, c="green", edgecolors="black", marker="o", label="Matched Data", zorder=3)

plt.xlabel(r"$M_{\mathrm{Rd}}\;[\mathrm{kNm}]$", fontsize=18)
plt.ylabel(r"$V_{\mathrm{Rd}}\;[\mathrm{kN}]$", fontsize=18)
plt.tick_params(axis="both", which="major", labelsize=12)
plt.grid(True)
plt.legend(loc="upper right", fontsize=9, frameon=True)
plt.tight_layout()
plt.show()
plt.close()

# ===================================
# Mean K-Fold Prediction with 95% CI
# ===================================

ci95_lower = mean_conn - 1.96 * std_conn
ci95_upper = mean_conn + 1.96 * std_conn


M_Rd_lower = ci95_lower * Mpl_y * M_cont
V_Rd_lower = ci95_lower * Vpl_y * V_cont

M_Rd_upper = ci95_upper * Mpl_y * M_cont
V_Rd_upper = ci95_upper * Vpl_y * V_cont

plt.figure(figsize=(8, 8))

# Mean K-Fold prediction
plt.plot(M_Rd_pred, V_Rd_pred, color="grey", linestyle="--", linewidth=2, marker="o", markersize=5, markerfacecolor="grey", markeredgecolor="black", zorder=2)
# Matched data
plt.scatter(df_percent_exact_matches["M_Rd"], df_percent_exact_matches["V_Rd"], s=40, c="green", edgecolors="black", marker="o", zorder=3)

# Lower and upper CI curves
plt.plot(M_Rd_lower, V_Rd_lower, color="grey", linestyle=":", linewidth=1.5,)
plt.plot(M_Rd_upper, V_Rd_upper, color="grey", linestyle=":", linewidth=1.5)

# Shaded CI region
Mx_ci = np.concatenate([M_Rd_upper, M_Rd_lower[::-1]])
Vy_ci = np.concatenate([V_Rd_upper, V_Rd_lower[::-1]])

plt.fill(Mx_ci, Vy_ci, color="green", alpha=0.15, zorder=0)

plt.xlabel(r"$M_{\mathrm{Rd}}\;[\mathrm{kNm}]$", fontsize=18)
plt.ylabel(r"$V_{\mathrm{Rd}}\;[\mathrm{kN}]$", fontsize=18)
plt.tick_params(axis="both", which="major", labelsize=12)
plt.grid(True)

handles = [Line2D([0], [0], color="grey", lw=2, linestyle="--", marker="o", markersize=6, markerfacecolor="grey", markeredgecolor="black", label="DNN Prediction"),
           Line2D([0], [0], color="grey", lw=2, linestyle=":", label="Lower & Upper Boundary\n of Predicted Resistance"),
           Line2D([0], [0], marker="o", color="green", markeredgecolor="black", linestyle="None", markersize=7, label="Selected Combination")]

plt.legend(handles=handles, loc="upper right", fontsize=11)
plt.tight_layout()
plt.show()
plt.close()


