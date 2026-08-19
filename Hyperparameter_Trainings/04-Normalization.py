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
from utils_no_normalization import preprocess_data_regression, ConnectionDataset, get_feature_names
import Helper
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from collections import defaultdict
from copy import deepcopy
from scipy.optimize import minimize
from pathlib import Path

from Settings import Directory, Plotting_Parameters
import time

# ==============================================================
# ----------------------- Data --------------------------------
# ==============================================================

df_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\02-Final_Code_Version\Data")   # <<< Change it >>>

# ==============================================================
# ---------------- Normalization helpers -----------------------
# ==============================================================

class MeanNormalizer:
    """
    Mean normalization: (x - mean) / (max - min), fitted on training data.
    Safe-guards zero ranges to avoid division by zero.
    """
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.range_ = X.max(axis=0) - X.min(axis=0)
        self.range_[self.range_ == 0.0] = 1.0
        return self
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.range_
    def inverse_transform(self, X):
        X = np.asarray(X, dtype=float)
        return X * self.range_ + self.mean_

class LogNormalizer:
    """
    Log scaling: x' = log(1 + x + shift), where shift >= 0 makes data positive.
    Auto-shifts columns with non-positive minimums. Inverse: exp(x') - 1 - shift.
    """
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        min_val = X.min(axis=0)
        self.shift_ = np.where(min_val <= 0, -min_val + 1e-6, 0.0)
        return self
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.log1p(X + self.shift_)
    def inverse_transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.expm1(X) - self.shift_

class IdentityScaler:
    """No-op scaler for y (or X) to keep the pipeline uniform."""
    def fit(self, X): 
        return self
    def transform(self, X): 
        return X
    def inverse_transform(self, X): 
        return X

class SKWrap:
    """Wrap sklearn scalers to match .fit/.transform/.inverse_transform API."""
    def __init__(self, scaler):
        self.scaler = scaler
    def fit(self, X):
        self.scaler.fit(X)
        return self
    def transform(self, X):
        return self.scaler.transform(X)
    def inverse_transform(self, X):
        if hasattr(self.scaler, "inverse_transform"):
            return self.scaler.inverse_transform(X)
        return X

def apply_feature_normalization(X_train, X_test, normalizer):
    """Fit normalizer on train and transform all splits."""
    if normalizer is None:
        return X_train, X_test, None
    normalization = normalizer.fit(X_train)
    return normalization.transform(X_train), normalization.transform(X_test), normalization

#=========================================================================================================================
# --------------------------------------------------- Main Script --------------------------------------------------------
#=========================================================================================================================

df_path = df_path / "Knee_Connection_Output_red.csv"
df = pd.read_csv(df_path)


all_stage_results = []

normalizers = {
    "StandardScaler": SKWrap(StandardScaler()),
    "mean_normalization": MeanNormalizer(),
    "minmax": SKWrap(MinMaxScaler(feature_range=(0, 1))),
    "robust": SKWrap(RobustScaler(with_centering=True, with_scaling=True)),
    "log": LogNormalizer(),
}

results_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\02-Final_Code_Version\Outputs")   # <<< Change it >>>

#============================================================================================
# ------------------------------ Train ensembles for each dropout ----------------------------
#============================================================================================

all_results = []

overall_start = time.perf_counter()
model_start = time.perf_counter()

#===============================================================
#--------------- Preparation for Training ----------------------
#===============================================================

X_train, X_test, y_train, y_test, train_id, test_id = preprocess_data_regression(df, test_size=0.2)

y_train_normalized = y_train.ravel()
y_test_normalized = y_test.ravel()

for name, x_normalizer in normalizers.items():
    
    # Normalize X
    X_train, X_test, _ = apply_feature_normalization(X_train, X_test, x_normalizer)

    
    train_ds = ConnectionDataset(X_train, y_train_normalized)
    test_ds  = ConnectionDataset(X_test, y_test_normalized)
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False)
    
    
    model = Helper.RegressionModel(input_size=X_train.shape[1], dropout_p=0.1)
    
    best_train_r2, best_train_epoch, best_val_r2, best_val_epoch, best_test_r2, best_test_epoch, history = Helper.train(model,
                            train_loader=train_loader,
                            test_loader=test_loader,
                            epochs=1000, lr=0.001, tag=f"{name}",
                            scheduler_kind="plateau", scheduler_kwargs={"factor": 0.5, "patience": 20, "min_lr": 1e-6},
                            print_every=1)
    
    model_time_s = time.perf_counter() - model_start
    overall_elapsed_s = time.perf_counter() - overall_start
    
    epochs_hist = [h["epoch"]   for h in history]
    train_r2_hist = [h["train_r2"]  for h in history]
    val_r2_hist = [h["val_r2"]  for h in history]
    test_r2_hist = [h["test_r2"]  for h in history]
    lr_hist     = [h["lr"]      for h in history]
    train_loss   = [h["train_loss"] for h in history]
    val_loss   = [h["val_loss"] for h in history]
    test_loss   = [h["test_loss"] for h in history]
    epoch_time = [h["epoch_time_s"] for h in history]
    elapsed_time = [h["elapsed_time_s"] for h in history]
    
    curve_df = pd.DataFrame({
            "Epoch": epochs_hist,
            "TrainR2": train_r2_hist,
            "ValR2": val_r2_hist,
            "TestR2": test_r2_hist,
            "LR": lr_hist,
            "TrainLoss": train_loss,
            "ValLoss": val_loss,
            "TestLoss": test_loss,
            "model_time_min": model_time_s / 60,
            "overall_elapsed_min": overall_elapsed_s / 60
        })
    
    curve_csv_path = (results_path /f"Model_tracking_info-normalization.csv") 
    curve_df.to_csv(curve_csv_path, index=False)
    
    all_results.append({
        "Epoch": epochs_hist,
        "TrainR2": train_r2_hist,
        "TestR2": test_r2_hist,
        "TrainLoss": train_loss,
        "TestLoss": test_loss,
        "best_train_r2": best_train_r2,
        "best_train_epoch": best_train_epoch,
        "best_val_r2": best_val_r2,
        "best_val_epoch": best_val_epoch,
        "best_test_r2": best_test_r2,
        "best_test_epoch": best_test_epoch,
        "model_time_min": model_time_s / 60,
        "overall_elapsed_min": overall_elapsed_s / 60
    })
    
    stage_results_path = (results_path / f"r2_results-normalization.csv")
    pd.DataFrame(all_results).to_csv(stage_results_path, index=False)
    save_path = (results_path /f"model-normalization.pth")
    
    torch.save(
    {
        "models": [model.state_dict()],
        # "X_scaler": X_scaler,
    }, save_path)
    




