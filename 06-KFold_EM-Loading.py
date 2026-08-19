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
import Helper
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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

df_balanced_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\12-MCD_Boosted_DE-Method\data\Knee_Connection_Output_red.csv")
df_balanced = pd.read_csv(df_balanced_path)

target = ["target"]
features = [ "A_x", "Iy_x", "Wely_x", "Wply_x", "fy_x", # "Profile x",
            "A_y", "Iy_y", "Wely_y", "Wply_y", "fy_y", # "Profile y",
            "Gamma", "Offset",
            "h_wid", "b_wid", "d_wid", "t_fwid", "t_wwid", 
            "t_stiffc", # "t_stiffb", 
            "V_contribution", "M_contribution"]


df_balanced_scaled = similitude(df_balanced.copy())
df_balanced_scaled.index = df_balanced.index

model_path =  Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\12-MCD_Boosted_DE-Method\data\alldata_training")
ensemble_path = model_path / "EM_kfold_alldata_p0.0.pth"

# Separate the target and features
X = df_balanced_scaled[features]
y = df_balanced_scaled[target].to_numpy().reshape(-1, 1)

# Load models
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

r2 = r2_score(y_true, final_mean)

error = final_mean - y_true
relative_error = error / (y_true)
error_percentage = relative_error * 100
abs_error_percentage = abs(error_percentage)

df_balanced["true_target"] = y_true
df_balanced["pred_target"] = final_mean
df_balanced["std"] = final_std 
df_balanced["abs_error_percentage"] = abs_error_percentage
df_balanced["cov"] = final_std / final_mean * 100


# ===================================
#  45-degree plot
# ===================================

fig, ax = plt.subplots(figsize=(7, 7))

# --- Scatter: prediction mean ---
ax.scatter(y_true, final_mean, s=15, facecolor="blue", edgecolors="black", linewidth=0.5, zorder=2)

# --- 45-degree reference line ---
lims = [0.5 * np.min(y_true), np.max(y_true) + 0.1 * np.min(y_true),]
ax.plot(lims, lims, color="red", linestyle="dotted", linewidth=1.5, zorder=3)

ax.set_xlim(lims)
ax.set_ylim(lims)

# --- Grid & labels ---
ax.grid(True, which="major", color="k", linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)

ax.set_xlabel("True Target", fontsize=10)
ax.set_ylabel("Predicted Target", fontsize=10)

ax.text(0.05, 0.95, f"$R^2$ = {r2:.4f}", transform=ax.transAxes, fontsize=12, verticalalignment="top", bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
# --- Save & show ---
# fig_path_scatter = results_path / "r2_scatter.png"
# plt.savefig(fig_path_scatter, dpi=200, bbox_inches="tight")
plt.show()
plt.close()