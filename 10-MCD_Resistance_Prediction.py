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
from utils import preprocess_data_regression, ConnectionDataset, get_feature_names
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LogNorm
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


# -----------
# Data
# -----------

df_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\10-MCD-Parametric_Study\data\df_balanced_grouped.csv")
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

model_path =  Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\10-MCD-Parametric_Study\data")
mcd_model = model_path / "Trained_Model_with_MCD_0.002.pth"
checkpoint = torch.load(mcd_model, map_location="cpu", weights_only=False)

X_scaler = checkpoint["X_scaler"]

# Restore model
model = Helper.RegressionModel(input_size=checkpoint["input_size"], dropout_p=0.002).to("cpu")
model.load_state_dict(checkpoint["model_state_dict"])


#===================================
# ----- Resistance Prediction ------
#===================================

random_row = df.sample(n=1)
# random_row = df.loc[[202013]].copy()
base_profile = random_row.copy()
base_profile_scaled = similitude(random_row.copy())

n_prediction= 20
feature_names = features

M_Rd_pred, V_Rd_pred, targets_predicted, M_cont, V_cont = Helper.get_MV_interaction_prediction_similitude(x_profile=base_profile, x_profile_scaled=base_profile_scaled,  model=model,
        scaler_x=X_scaler, feature_names=feature_names, n_predictions=n_prediction, device="cpu")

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
plt.scatter(M_Rd_pred, V_Rd_pred, s=20, c="grey", edgecolors="black", zorder=1)
plt.plot(M_Rd_pred, V_Rd_pred, color="grey", label="DNN Prediction", linestyle="--", marker="o", markeredgecolor="black", zorder=1)

plt.scatter(df_percent_exact_matches["M_Rd"], df_percent_exact_matches["V_Rd"], s=40, c="green", edgecolors="black", marker="o", label="Matched Data", zorder=3)

plt.xlabel(r"$M_{\mathrm{Rd}}\;[\mathrm{kNm}]$", fontsize=18)
plt.ylabel(r"$V_{\mathrm{Rd}}\;[\mathrm{kN}]$", fontsize=18)
plt.tick_params(axis="both", which="major", labelsize=12)
plt.grid(True)
plt.legend(loc="upper right", fontsize=9, frameon=True)
plt.tight_layout()
# save_interaction_curve_CI = results_path / f"Interaction_Curve-good_pred.svg"
# plt.savefig(save_interaction_curve_CI, dpi=200)
plt.show()
plt.close()


# ===================================
# Intereaction Curve w/ CIs 
# ===================================

target = ["target"]
features = [ "A_x", "Iy_x", "Wely_x", "Wply_x", "fy_x",
             "A_y", "Iy_y", "Wely_y", "Wply_y", "fy_y",
             "Gamma", "Offset",
             "h_wid", "b_wid", "d_wid", "t_fwid", "t_wwid", 
             "t_stiffc",
             "V_contribution", "M_contribution" ]

X_mcd = pd.DataFrame(np.repeat(base_profile_scaled[features].to_numpy(dtype=float), repeats=n_prediction,axis=0), columns=features)
targets_predicted = np.asarray(targets_predicted, dtype=float).reshape(-1)
X_mcd["target"] =  targets_predicted

M_cont = np.asarray(M_cont, dtype=float).reshape(-1)
V_cont = np.asarray(V_cont, dtype=float).reshape(-1)

M = np.linspace(1, 0, n_prediction)
V = np.linspace(0, 1, n_prediction)

X_mcd["M_contribution"] = M / np.sqrt(M**2 + V**2)
X_mcd["V_contribution"] = V / np.sqrt(M**2 + V**2)

X = X_mcd[features]                   
y = X_mcd[target].to_numpy()          

row_standard = X_scaler.transform(X)    
y_conn_normalized =y.ravel()

# Create dataset & loader
row_ds = ConnectionDataset(row_standard, y_conn_normalized)
row_loader = DataLoader(row_ds, batch_size=64, shuffle=False)

T = 200
preds_T_norm = Helper.mc_dropout_predictions(model, row_loader, T=T, return_samples=True)  # (T, N=1)
preds_T_orig = np.asarray([np.asarray(run, dtype=float).reshape(-1) for run in preds_T_norm], dtype=float)

mean_conn = preds_T_orig.mean(axis=0)          
std_conn  = preds_T_orig.std(axis=0, ddof=1)   
preds_conn = np.where(preds_T_orig > 0, preds_T_orig, 0)


n_points, n_models = preds_conn.shape

for k in range(n_points):
    X_mcd[f"target_predictions_{k+1}"] = preds_conn[k, :]


CI_lower_MCD = targets_predicted - 1.96* std_conn
CI_upper_MCD = targets_predicted + 1.96* std_conn

Mpl_y = float(base_profile["Mpl_y"].iloc[0])
Vpl_y = float(base_profile["Vpl_y"].iloc[0])

# Lower/upper confidence curves
M_low = CI_lower_MCD * Mpl_y * M_cont
V_low = CI_lower_MCD * Vpl_y * V_cont

M_up  = CI_upper_MCD  * Mpl_y * M_cont
V_up  = CI_upper_MCD  * Vpl_y * V_cont

plt.figure(figsize=(8,8))
# for k in range(n_points):
#     t = X_mcd[f"target_predictions_{k+1}"].to_numpy(dtype=float)   # (n_points,)
#     M_k = t * M_cont * base_profile["Mpl_y"]
#     V_k = t * V_cont * base_profile["Vpl_y"]

#     plt.scatter(M_k, V_k, s=5, c="blue", label="MCD predictions" if k == 0 else None, zorder=1)

# Mean curve
plt.scatter(M_Rd_pred, V_Rd_pred, s=15, c="grey", edgecolors="black",zorder=1)
plt.plot(M_Rd_pred, V_Rd_pred, linestyle="--", color="grey", marker="o", markeredgecolor="black", markersize=5, label="DNN prediction", zorder=1)

plt.plot(M_low, V_low, color="grey", linestyle="--", label="Lower & Upper Boundary\n of Predicted Resistance", zorder=1)
plt.plot(M_up, V_up, color="grey", linestyle="--", zorder=1)
# Exact matches
plt.scatter(df_percent_exact_matches["M_Rd"], df_percent_exact_matches["V_Rd"], s=40, c="green", edgecolors="black", marker="o", label="Matched Data", zorder=3)


# Confidence “envelope” (polygon fill)
Mx = np.concatenate([M_up, M_low[::-1]])
Vy = np.concatenate([V_up, V_low[::-1]])
plt.fill(Mx, Vy, color="lightgreen", alpha=0.35, zorder=0)


plt.xlabel(r"$M_{\mathrm{Rd}}\;[\mathrm{kN}]$", fontsize=18)
plt.ylabel(r"$V_{\mathrm{Rd}}\;[\mathrm{kN}]$", fontsize=18)
plt.tick_params(axis="both", which="major", labelsize=12)
plt.grid(True)
plt.legend(loc="upper right", fontsize=9, frameon=True)
plt.tight_layout()
# save_interaction_curve_CI = results_path / f"Interaction_Curve-CIs-MCD.svg"
# plt.savefig(save_interaction_curve_CI, dpi=200)
plt.show()













