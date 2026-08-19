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
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from collections import defaultdict
from copy import deepcopy
from scipy.optimize import minimize
from pathlib import Path

from Settings import Directory, Plotting_Parameters
from Similitude import similitude
import time

# ==============================================================
# ----------------------- Data --------------------------------
# ==============================================================

df_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\00-Data\Knee_Connection_Output_red.csv")
df = pd.read_csv(df_path)

target = ["target"]
features = [ "A_x", "Iy_x", "Wely_x", "Wply_x", "fy_x", # "Profile x",
            "A_y", "Iy_y", "Wely_y", "Wply_y", "fy_y", # "Profile y",
            "Gamma", "Offset",
            "h_wid", "b_wid", "d_wid", "t_fwid", "t_wwid", 
            "t_stiffc", # "t_stiffb", 
            "V_contribution", "M_contribution"]


df_scaled = similitude(df.copy())
df_scaled.index = df.index
device = "cpu"

model_path =  Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\02-Results\02-Architectures\128-64-32-16-8-1\07_Best-Model")
model = model_path / "Best_model.pth"

# Separate the target and features
X = df_scaled[features]
y = df_scaled[target].to_numpy().reshape(-1, 1)


checkpoint = torch.load(model, map_location=device)

X_scaler = checkpoint["X_scaler"]

input_size = X.shape[1]

model = Helper.RegressionModel(input_size=input_size, dropout_p=0.1)
model.load_state_dict(checkpoint["models"][0])
model.to(device)
model.eval()

X_scaled = X_scaler.transform(X)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)

with torch.no_grad():
    y_pred = model(X_tensor)

y_pred = y_pred.cpu().numpy().flatten()
y_true = y.flatten()
r2 = r2_score(y_true, y_pred)


error = y_pred - y_true
relative_error = error / (y_true)
error_percentage = relative_error * 100
abs_error_percentage = abs(error_percentage)

df["true_target"] = y_true
df["preds"] = y_pred
df["abs_error_percentage"] = abs_error_percentage


# ===================================
#  45-degree plot
# ===================================

fig, ax = plt.subplots(figsize=(7, 7))
# --- Scatter: prediction mean ---
ax.scatter(y_true, y_pred, s=15, facecolor="blue", edgecolors="black", linewidth=0.5,zorder=2)
# --- 45-degree reference line ---
lims = [0.5 * np.min(y_true), np.max(y_true) + 0.1 * np.min(y_true)]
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

# ===================================
#  Training loss vs Test loss plot
# ===================================
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

n_train = len(X_train)
n_test = len(X_test)

loss_csv_path = model_path / "Model_tracking_info_best_model.csv"
loss_df = pd.read_csv(loss_csv_path)

loss_df["TrainLoss"] = loss_df["TrainLoss"] / n_train
loss_df["TestLoss"] = loss_df["TestLoss"] / n_test

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(loss_df["Epoch"], loss_df["TrainLoss"], label="Training loss", linewidth=1.5)
ax.plot(loss_df["Epoch"], loss_df["TestLoss"], label="Test loss", linewidth=1.5)

ax.set_xlabel("Epoch", fontsize=10)
ax.set_ylabel("Loss", fontsize=10)

ax.grid(True, which="major", color="k", linestyle="--", linewidth=0.5, alpha=0.5)
ax.legend(fontsize=9)
plt.show()
plt.close()

