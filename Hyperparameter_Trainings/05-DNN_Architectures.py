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
import time

# ==============================================================
# ----------------------- Data --------------------------------
# ==============================================================

df_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\02-Final_Code_Version\Data")   # <<< Change it >>>


# ==============================================================
# ------------------- DNN Architecture -------------------------
# ==============================================================


class RegressionModel(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: list[int], output_size: int = 1, dropout_p: float = 0.1, use_batch_norm: bool = True,):
        super().__init__()
        layers = []
        previous_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(previous_size, hidden_size))

            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))
                
            layers.append(nn.GELU())

            if dropout_p > 0:
                layers.append(nn.Dropout(dropout_p))

            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, output_size))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

#=========================================================================================================================
# --------------------------------------------------- Main Script --------------------------------------------------------
#=========================================================================================================================

df_path = df_path / "Knee_Connection_Output_red.csv"
df = pd.read_csv(df_path)

all_stage_results = []

results_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\02-Final_Code_Version\Outputs")   # <<< Change it >>>

#============================================================================================
# ------------------------------ Train ensembles for each dropout ----------------------------
#============================================================================================

all_results = []

architectures = {
    "54-27-18-1": [54, 27, 18],
    "54-54-27-18-1": [54, 54, 27, 18],
    "128-64-32-16-8-1": [128, 64, 32, 16, 8],
    "128-128-64-32-16-8-1": [128, 128, 64, 32, 16, 8],
}


overall_start = time.perf_counter()
model_start = time.perf_counter()

#===============================================================
#--------------- Preparation for Training ----------------------
#===============================================================

X_train, X_test, y_train, y_test, train_id, test_id, X_scaler = preprocess_data_regression(df, test_size=0.2)

y_train_normalized = y_train.ravel()
y_test_normalized = y_test.ravel()

train_ds = ConnectionDataset(X_train, y_train_normalized)
test_ds  = ConnectionDataset(X_test, y_test_normalized)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False)

for name, hidden_sizes in architectures.items():
    model = RegressionModel(input_size=X_train.shape[1], hidden_sizes=hidden_sizes, output_size=1, dropout_p=0.1) 
  
    best_train_r2, best_train_epoch, best_val_r2, best_val_epoch, best_test_r2, best_test_epoch, history = Helper.train(model,
                            train_loader=train_loader,
                            test_loader=test_loader,
                            epochs=1000, lr=0.001, tag=name,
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
    
    curve_csv_path = (results_path /f"Model_tracking_info-DNN_architectures.csv") 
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
    
    stage_results_path = (results_path / f"r2_results-DNN_architectures.csv")
    pd.DataFrame(all_results).to_csv(stage_results_path, index=False)
    save_path = (results_path /f"model-DNN_architectures.pth")
    
    torch.save(
    {
        "models": [model.state_dict()],
        "X_scaler": X_scaler,
    }, save_path)
    




