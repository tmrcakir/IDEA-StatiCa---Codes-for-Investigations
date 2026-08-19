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


# -----------
# Data
# -----------

df_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\02-Final_Code_Version\Data\Knee_Connection_Output_red.csv")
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

model_path =  Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\02-Final_Code_Version\Trained_Models")
ensemble_path = model_path / "ensemble_for_alldata_p0.002.pth"

# Separate the target and features
X = df_scaled[features]
y = df_scaled[target].to_numpy().reshape(-1, 1)

# Load models
ensemble_models, X_scaler = Helper.load_ensemble(pth_path=ensemble_path, input_size=X.shape[1], dropout_p=0.002, device="cpu")
X_scaled = X_scaler.transform(X)
X_ensemble = torch.from_numpy(X_scaled).float().to("cpu")

y_preds_mean, y_preds_std, predictions = Helper.ensemble_predict(ensemble_models, X_ensemble)
y_true = y.flatten()

error = y_preds_mean - y_true
relative_error = error / (y_true)
error_percentage = relative_error * 100
abs_error_percentage = abs(error_percentage)

df["true_target"] = y_true
df["pred_target"] = y_preds_mean
df["std"] = y_preds_std 
df["abs_error_percentage"] = abs_error_percentage
df["cov"] = y_preds_std / y_preds_mean * 100


#===================================
# ----- Resistance Prediction ------
#===================================

random_row = df.sample(n=1)
# random_row = df.loc[[202013]].copy()
base_profile = random_row.copy()
base_profile_scaled = similitude(random_row.copy())

n_prediction= 20
feature_names = features

M_Rd_pred, V_Rd_pred, targets_predicted, mean_conn, std_conn, preds_conn, M_cont, V_cont = Helper.get_MV_interaction_prediction_EM(x_profile=base_profile, x_profile_scaled=base_profile_scaled,  models=ensemble_models,
        scaler_x=X_scaler, feature_names=feature_names, n_predictions=n_prediction, device="cpu")

FEATURES: list[str] = [
"Profile_x", "h_x","b_x","tw_x","tf_x","A_x","Av_x","Iy_x","Wely_x","Wply_x",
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


plt.figure(figsize=(7,7))
plt.scatter(M_Rd_pred, V_Rd_pred, s=20, c="grey", edgecolors="black", zorder=1)
plt.plot(M_Rd_pred, V_Rd_pred, color="grey", label="DNN Prediction", linestyle="--", zorder=1)

plt.scatter(df_percent_exact_matches["M_Rd"], df_percent_exact_matches["V_Rd"], s=40, c="green", marker="o", label="Matched Data", zorder=3)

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

mean_conn = np.asarray(mean_conn, dtype=float).reshape(-1)
std_conn = np.asarray(std_conn, dtype=float).reshape(-1)
M_cont = np.asarray(M_cont, dtype=float).reshape(-1)
V_cont = np.asarray(V_cont, dtype=float).reshape(-1)

CI_lower = mean_conn - 1.96* std_conn
CI_upper = mean_conn + 1.96* std_conn

Mpl_y = float(base_profile["Mpl_y"].iloc[0])
Vpl_y = float(base_profile["Vpl_y"].iloc[0])

# Lower/upper confidence curves
M_low = CI_lower * Mpl_y * M_cont
V_low = CI_lower * Vpl_y * V_cont

M_up  = CI_upper  * Mpl_y * M_cont
V_up  = CI_upper  * Vpl_y * V_cont


X_gp = pd.DataFrame(np.repeat(base_profile[feature_names].to_numpy(dtype=float), repeats=n_prediction, axis=0),columns=feature_names)

plt.figure(figsize=(8,8))
plt.scatter(M_Rd_pred, V_Rd_pred, s=20, c="grey", edgecolors="black", zorder=1)
plt.plot(M_Rd_pred, V_Rd_pred, color="grey", label="DNN prediction",  linestyle="--", marker="o", zorder=1)

plt.plot(M_low, V_low, color="grey", linestyle="--", label="Lower & Upper Boundary\n of Predicted Resistance", alpha = 0.6, zorder=1)
plt.plot(M_up, V_up, color="grey", linestyle="--", alpha = 0.6, zorder=1)

# -------------------------------- Exact matches -------------------------
plt.scatter(df_percent_exact_matches["M_Rd"], df_percent_exact_matches["V_Rd"], s=40, c="green", marker="o", label="Matched Data", zorder=3)

Mx_std = np.concatenate([M_up, M_low[::-1]])
Vy_std = np.concatenate([V_up, V_low[::-1]])
plt.fill(Mx_std, Vy_std, color="green", alpha=0.1, zorder=0)

plt.xlabel(r"$M_{\mathrm{Rd}}\;[\mathrm{kNm}]$", fontsize=18)
plt.ylabel(r"$V_{\mathrm{Rd}}\;[\mathrm{kN}]$", fontsize=18)
plt.tick_params(axis="both", which="major", labelsize=12)
plt.grid(True)
plt.legend(loc="upper right", fontsize=9, frameon=True)
plt.tight_layout()
# save_interaction_curve_CI = results_path / f"Interaction_Curve-CIs.svg"
# plt.savefig(save_interaction_curve_CI, dpi=200)
plt.show()
plt.close()






