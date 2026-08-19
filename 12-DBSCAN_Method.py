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
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from kneed import KneeLocator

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

df_grouped_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\14-DBScan\Data\Knee_Connection_Output_red_grouped.csv")
df_grouped = pd.read_csv(df_grouped_path)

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


df_grouped_scaled = similitude(df_grouped.copy())
df_grouped_scaled.index = df_grouped.index

model_path =  Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\12-MCD_Boosted_DE-Method\data\alldata_training")
ensemble_path = model_path / "ensemble_for_alldata_p0.002.pth"


# Separate the target and features
X = df_grouped_scaled[features]
y = df_grouped_scaled[target].to_numpy().reshape(-1, 1)

# Load models
ensemble_models, X_scaler = Helper.load_ensemble(pth_path=ensemble_path, input_size=X.shape[1], dropout_p=0.002, device="cpu")

X_scaled = X_scaler.transform(X)
X_ensemble = torch.from_numpy(X_scaled).float().to("cpu")

y_preds_mean, y_preds_std, predictions = Helper.ensemble_predict( ensemble_models,   X_ensemble)
y_true = y.flatten()

error = y_preds_mean - y_true
relative_error = error / (y_true)
error_percentage = relative_error * 100
abs_error_percentage = abs(error_percentage)

df_grouped["true_target"] = y_true
df_grouped["pred_target"] = y_preds_mean
df_grouped["std"] = y_preds_std 
df_grouped["abs_error_percentage"] = abs_error_percentage
df_grouped["cov"] = y_preds_std / y_preds_mean * 100


# -------------
# DBScan Hyperparameter Optimization
# -------------
df_group = df_grouped[df_grouped["dbscan_group"] == "HEB1000-HEB900__no_stiff_no_wid__S 275__gamma_30deg"] # Worst cases because of FEM-based calculation mistake

features = ["M_norm", "V_norm"]
X_map = df_group[features].copy()

scaler = StandardScaler()
X_map_scaled = scaler.fit_transform(X_map)

min_samples = 3

neighbors = NearestNeighbors(n_neighbors=min_samples)
neighbors_fit = neighbors.fit(X_map_scaled)

distances, indices = neighbors_fit.kneighbors(X_map_scaled)

# Distance to the k-th nearest neighbor
k_distances = distances[:, -1]
# Sort distances
k_distances = np.sort(k_distances)

x = np.arange(len(k_distances))

kneedle = KneeLocator(x, k_distances, curve="convex", direction="increasing")
eps = k_distances[kneedle.knee]

plt.figure(figsize=(8,5))
plt.plot(k_distances, label="k-distance")
plt.axvline(kneedle.knee, color='red', linestyle='--', label='Elbow')
plt.axhline(eps, color='green', linestyle='--', label=f'eps={eps:.3f}')
plt.xlabel("Sorted points")
plt.ylabel("Distance")
plt.title("Choosing eps using KneeLocator")
plt.legend()
plt.grid()
plt.show()

# -------------
# DBScan
# -------------

features = ["M_norm", "V_norm"]
df_grouped["cluster"] = np.nan

group_results = {}
group_scalers = {}
group_models = {}

for group_name, group in df_grouped.groupby("dbscan_group",dropna=False):
    
    group = group.dropna(subset=features).copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(group[features])

    model = DBSCAN(eps=0.41, min_samples=3)
    labels = model.fit_predict(X_scaled)

    df_grouped.loc[group.index, "cluster"] = labels

    group["cluster"] = labels
    group_results[group_name] = group
    group_scalers[group_name] = scaler
    group_models[group_name] = model

# -------------
# Detection
# -------------

processed_mask = df_grouped["cluster"].notna()

df_grouped.loc[processed_mask,"cluster_name"] = np.where(
    df_grouped.loc[processed_mask, "cluster"] == -1,
    (df_grouped.loc[processed_mask, "dbscan_group"]+ "__noise"),
    (df_grouped.loc[processed_mask, "dbscan_group"]+ "__cluster_"+ df_grouped.loc[processed_mask,"cluster"].astype(int).astype(str)))

df_noise = df_grouped[df_grouped["cluster"] == -1].copy()

# -------------
# Filter for Classes
# -------------

# Threshold values
error_thr = 3.0
cov_thr = 2

# Masks for the four quadrants
df_noise["LELU"] = ((df_noise["cov"] < cov_thr) & (df_noise["abs_error_percentage"] < error_thr))
df_noise["HELU"] = ((df_noise["cov"] < cov_thr) & (df_noise["abs_error_percentage"] > error_thr))
df_noise["LEHU"] = ((df_noise["cov"] > cov_thr) & (df_noise["abs_error_percentage"] < error_thr))
df_noise["HEHU"] = ((df_noise["cov"] > cov_thr) & (df_noise["abs_error_percentage"] > error_thr))   

df_filtered = df_noise[~df_noise["LELU"]].copy()


# -------------
# Plot 
# -------------
selected_group = df_filtered["dbscan_group"].dropna().sample(n=1, random_state=None).iloc[0]
# selected_group = "HEB1000-HEB900__no_stiff_no_wid__S 275__gamma_30deg"
df_selected_whole = df_grouped[df_grouped["dbscan_group"] == selected_group].copy()

plot_df = df_selected_whole.copy()
unique_labels = sorted(plot_df["cluster"].unique())
colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))

fig, ax = plt.subplots(figsize=(8, 8))
cluster_handles = []
for cluster, col in zip(sorted(plot_df["cluster"].unique()), colors):
    cluster_subset = plot_df[plot_df["cluster"] == cluster]
    if cluster == -1: 
        point_color = "red"
        point_alpha = 1
        point_label = f"Cluster {cluster}"
    else:
        point_color = col
        point_alpha = 1
        point_label = f"Cluster {cluster}"
    
    plt.scatter(cluster_subset['M_norm'], cluster_subset['V_norm'], s=160, c=[point_color], alpha=point_alpha, edgecolor="k", marker="^")
    cluster_handles.append(Line2D([0], [0], color=point_color, linewidth=3, linestyle="-", label=point_label))
    
# -------------------------------------------------
# Axis labels and formatting
# -------------------------------------------------
ax.set_xlabel(r"$M_{\mathrm{norm}}$", fontsize=18)
ax.set_ylabel(r"$V_{\mathrm{norm}}$",fontsize=18)
ax.tick_params(axis="both",which="major",labelsize=12)
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(-0.05, 1.05)

handles = [Line2D([0],[0],marker="^",linestyle="None",markerfacecolor="grey",markeredgecolor="k",markersize=12,alpha=1,label="IDEA StatiCa Calculations"),]

ax.legend(handles=handles + cluster_handles,loc="upper right",fontsize=11,title="DBSCAN Results",)
ax.grid(True)
plt.show()












