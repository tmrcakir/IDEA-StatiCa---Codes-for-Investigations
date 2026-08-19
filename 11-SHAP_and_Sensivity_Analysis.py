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

from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import mahalanobis
import numpy.linalg as la

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import umap
import numpy as np
import matplotlib.pyplot as plt
import shap

# -----------
# Data
# -----------

df_balanced_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\11-Detection_HE_Profiles\data\df_hea_heb_ipe.csv")
df_balanced = pd.read_csv(df_balanced_path)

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


df_balanced_scaled = similitude(df_balanced.copy())
df_balanced_scaled.index = df_balanced.index

model_path =  Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\09-EM-Parametric_Study\data")
ensemble_path = model_path / "ensemble_for_whole_balanceddata.pth"

# Separate the target and features
X = df_balanced_scaled[features]
y = df_balanced_scaled[target].to_numpy().reshape(-1, 1)

# Load models
ensemble_models, X_scaler = Helper.load_ensemble(pth_path=ensemble_path, input_size=X.shape[1], dropout_p=0.0, device="cpu")
X_scaled = X_scaler.transform(X)
# --------------------------------------------------
# 1) Scale feature space
# --------------------------------------------------
features = ["A_x", "Iy_x", "Wely_x", "Wply_x", "fy_x",
            "A_y", "Iy_y", "Wely_y", "Wply_y", "fy_y",
            "Gamma", "Offset",
            "h_wid", "b_wid", "d_wid", "t_fwid", "t_wwid",
            "t_stiffc",
            "V_contribution", "M_contribution"]
    
# -----------------------------
# Gradient-based Sensivity Analysis
# -----------------------------

model = ensemble_models[0]
gradients = Helper.compute_gradients(model, X_scaled)

plt.figure(figsize=(10, 5))
plt.bar(features, (gradients).mean(axis=0))
# plt.xlabel("Inputs")
plt.xticks(rotation=45, ha="right")
plt.ylabel("Mean Absolute Sensitivity")
plt.grid()
plt.tight_layout()
# --- Save & show ---
# results_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\13-Gradient-based_Sensitivity\Results")
# fig_path_scatter = results_path / f"NonAbs_Gradient-based_Sensivitiy.svg"
# plt.savefig(fig_path_scatter, dpi=200, bbox_inches="tight")
plt.show()


# -----------------------------
# SHAP Analysis
# -----------------------------


X_tensor = torch.from_numpy(X_scaled).float().to("cpu")

rng = np.random.default_rng(42)
background_idx = rng.choice(len(X_scaled), size=min(200, len(X_scaled)), replace=False)
explain_idx = rng.choice(len(X_scaled), size=min(1000, len(X_scaled)), replace=False)

background = torch.from_numpy(X_scaled[background_idx]).float().to("cpu")
X_explain = torch.from_numpy(X_scaled[explain_idx]).float().to("cpu")

all_shap_values = []

for model in ensemble_models:
    model.eval()
    explainer = shap.GradientExplainer(model, background)
    sv = explainer.shap_values(X_explain)

    if isinstance(sv, list):
        sv = sv[0]

    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 0]
        
    all_shap_values.append(sv)

ensemble_shap_values = np.mean(all_shap_values, axis=0)
X_explain_df = pd.DataFrame(X.iloc[explain_idx].to_numpy(), columns=features)

results_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\13-Gradient-based_Sensitivity\Results")
results_path.mkdir(parents=True, exist_ok=True)

# -----------------------------
# SHAP beeswarm plot
# -----------------------------
shap.summary_plot(ensemble_shap_values, X_explain_df, feature_names=features, show=False)
ax = plt.gca()
ax.set_xlabel("SHAP value", fontsize=12)
# plt.gcf().savefig(results_path / "SHAP_Analysis.svg", format="svg", dpi=200, bbox_inches="tight")
plt.show()
plt.close()


# -----------------------------
# SHAP bar plot
# -----------------------------
shap.summary_plot(ensemble_shap_values, X_explain_df, feature_names=features, plot_type="bar", show=False)
ax = plt.gca()
ax.set_xlabel("Mean SHAP value", fontsize=12)
# plt.gcf().savefig(results_path / "SHAP_Analysis-Bar_plot.svg", format="svg", dpi=200, bbox_inches="tight")
plt.show()
plt.close()

