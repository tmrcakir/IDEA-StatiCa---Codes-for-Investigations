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

# ==============================================================
# ----------------------- Data --------------------------------
# ==============================================================

df_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\09-EM-Parametric_Study\data")   # <<< Change it >>>

#=========================================================================================================================
# --------------------------------------------------- Main Script --------------------------------------------------------
#=========================================================================================================================


df_percent_path = df_path / "df_balanced_grouped.csv"
df_percent = pd.read_csv(df_percent_path)
df_percent_scaled = similitude(df_percent.copy())

model_save_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\03-Active_Learning\06-Model_Saving")
save_path = model_save_path / f"ensemble_for_data.pth"

N_ENSEMBLE = 10

# Learning Rate
Learning_Rate = 0.001

all_results = []

overall_start = time.perf_counter()
model_start = time.perf_counter()

#===============================================================
#--------------- Preparation for Training ----------------------
#===============================================================
    

X_train, X_test, y_train, y_test, train_id, test_id, X_scaler = preprocess_data_regression(df_percent_scaled, test_size=0.2)

y_train = y_train.ravel()
y_test = y_test.ravel()

# Build datasets/loaders
train_ds = ConnectionDataset(X_train, y_train)
test_ds = ConnectionDataset(X_test, y_test)

train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

#============================================================================================
# ------------------------------------- Train (N Models)-----------------------------------------------
#============================================================================================

ensemble_models = []

input_size = X_train.shape[1]

for k in range(N_ENSEMBLE):

    model = Helper.RegressionModel(input_size=input_size, dropout_p=0.0)


    best_train_r2, best_train_epoch, best_test_r2, best_test_epoch, history = Helper.train(model,
                                                        train_loader=train_loader,
                                                        test_loader=test_loader,
                                                        epochs=1000, lr=Learning_Rate, tag=f"model {k+1}/{N_ENSEMBLE}",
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

    model_info_df = pd.DataFrame({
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
    
    results_path = Path(f"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\03-Active_Learning\05-Results\Data")
    results_path.mkdir(parents=True, exist_ok=True)
    model_info_csv_path = results_path / f"Model_tracking_info_{k+1}.csv"
    model_info_df.to_csv(model_info_csv_path, index=False)
    
    ensemble_models.append(model)
    all_results.append({
        "k": k,
        "best_train_r2": best_train_r2,
        "best_train_epoch": best_train_epoch
    })

torch.save(
{
    "models": [m.state_dict() for m in ensemble_models],
    "X_scaler": X_scaler,
}, save_path)

print(f"\nSaved new ensemble to: {save_path}")




