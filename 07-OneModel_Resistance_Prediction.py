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

from torch.utils.data import DataLoader
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from utils import preprocess_data_regression, ConnectionDataset, get_feature_names
import Helper
from Helper import RegressionModel
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from collections import defaultdict
from copy import deepcopy
from scipy.optimize import minimize
from pathlib import Path

from Settings import Directory, Plotting_Parameters

# ==============================================================
# ----------------------- Data --------------------------------
# ==============================================================

DATA_FILE = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\00-Data\Knee_Connection_Output_red.csv")
results_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\Full_Uncertainty")
model_save_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\01-Saved Models\04-Data_gap")

#=========================================================================================================================
# --------------------------------------------------- Main Script --------------------------------------------------------
#=========================================================================================================================

# --- Load data ---
df_full = pd.read_csv(DATA_FILE).reset_index(drop=True)


target = ["target"]
features = [ "A_x", "Iy_x", "Wely_x", "Wply_x", "fy_x", # "Profile x",
            "A_y", "Iy_y", "Wely_y", "Wply_y", "fy_y", # "Profile y",
            "Gamma", "Offset",
            "h_wid", "b_wid", "d_wid", "t_fwid", "t_wwid", 
            "t_stiffc", # "t_stiffb", 
            "V_contribution", "M_contribution"]

# Separate the target and features
X = df_full[features]
y = df_full[target].to_numpy().reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

y_tr_normalized   = y_tr.ravel()
y_val_normalized  = y_val.ravel()
y_test_normalized = y_test.ravel()

specific_model_file = "model_p100.pth"
loaded_model_path = model_save_path / specific_model_file
model = torch.load(loaded_model_path,map_location="cpu",weights_only=False)

#===================================
# ----- Resistance Prediction ------
#===================================

random_row = df_full.sample(n=1)
base_profile = random_row.copy()

n_prediction= 20
feature_names = features


M_Rd_pred, V_Rd_pred, targets_predicted = Helper.get_MV_interaction_prediction(x_profile=base_profile,  model=model,
        scaler_x=scaler, feature_names=feature_names, n_predictions=n_prediction, device="cpu")

FEATURES: list[str] = [
"h_x","b_x","tw_x","tf_x","A_x","Av_x","Iy_x","Wely_x","Wply_x",
"Steel grade_x","fy_x","tau_x","Vpl_x","Mpl_x",
"Profile_y","h_y","b_y","tw_y","tf_y","A_y","Av_y","Iy_y","Wely_y","Wply_y",
"Steel grade_y","fy_y","tau_y","Vpl_y","Mpl_y",
"Gamma","t_stiffc","h_wid","b_wid","d_wid","t_fwid","t_wwid","t_stiffb","Offset",
]

base_values = base_profile.iloc[0][FEATURES]

mask_percent_data = (df_full[FEATURES].eq(base_values, axis="columns").all(axis=1))
df_percent_exact_matches = df_full.loc[mask_percent_data].copy()

plt.figure(figsize=(7,7))
plt.scatter(M_Rd_pred, V_Rd_pred, s=20, c="grey", edgecolors="black", zorder=1)
plt.plot(M_Rd_pred, V_Rd_pred, color="grey", label="DNN Prediction", linestyle="--", marker="o", zorder=1)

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


