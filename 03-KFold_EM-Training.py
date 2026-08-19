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
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from kfold import preprocess_data_regression, ConnectionDataset, get_feature_names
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

df_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\12-MCD_Boosted_DE-Method\data")



#=========================================================================================================================
# --------------------------------------------------- Main Script --------------------------------------------------------
#=========================================================================================================================

N_ENSEMBLE = 10
BASE_SEED = 1000

Learning_Rate = 0.001

# dropout_rates = [0.001, 0.002, 0.003, 0.01, 0.1]
dropout_rates = [0.0]

df_percent_path = df_path / "Knee_I_Output_reduced-3.7p.csv"
df_percent = pd.read_csv(df_percent_path)
df_percent_scaled = similitude(df_percent.copy())

all_stage_results = []

results_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\04-Model_Uncertainty\12-MCD_Boosted_DE-Method\Results\kfold")

#============================================================================================
# --------------------------------- Train ensembles -----------------------------------------
#============================================================================================

X_all, y_all, idx_all = preprocess_data_regression(df_percent_scaled)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

for dropout_p in dropout_rates:

    all_results = []
    all_fold_models = []

    overall_start = time.perf_counter()

    for fold, (train_idx, test_idx) in enumerate(kf.split(X_all), start=1):

        X_train_raw = X_all.iloc[train_idx]
        X_test_raw  = X_all.iloc[test_idx]

        y_train = y_all[train_idx]
        y_test  = y_all[test_idx]

        train_id = idx_all[train_idx]
        test_id  = idx_all[test_idx]

        # Fit scaler only on this fold's training data
        X_scaler = StandardScaler()
        X_train = X_scaler.fit_transform(X_train_raw)
        X_test  = X_scaler.transform(X_test_raw)

        y_train_normalized = y_train.ravel()
        y_test_normalized  = y_test.ravel()

        train_ds = ConnectionDataset(X_train, y_train_normalized)
        test_ds  = ConnectionDataset(X_test, y_test_normalized)

        train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
        test_loader  = DataLoader(test_ds, batch_size=512, shuffle=False)

        input_size = X_train.shape[1]

        ensemble_models = []
        fold_model_results = []

        for k in range(N_ENSEMBLE):

            torch.manual_seed(BASE_SEED + k)
            np.random.seed(BASE_SEED + k)

            model_start = time.perf_counter()

            model = Helper.RegressionModel(input_size=input_size, dropout_p=dropout_p)

            best_train_r2, best_train_epoch, best_test_r2, best_test_epoch, history = Helper.train(
                model, train_loader=train_loader, test_loader=test_loader,
                epochs=500, lr=Learning_Rate, tag=f"fold {fold} | model {k+1}/{N_ENSEMBLE}",
                scheduler_kind="plateau", scheduler_kwargs={"factor": 0.5, "patience": 20, "min_lr": 1e-6},
                min_epochs=1, patience=5, print_every=1)

            model_time_s = time.perf_counter() - model_start
            overall_elapsed_s = time.perf_counter() - overall_start

            ensemble_models.append(model)

            model_result = {
                "fold": fold,
                "model": k + 1,
                "best_train_r2": best_train_r2,
                "best_train_epoch": best_train_epoch,
                "best_test_r2": best_test_r2,
                "best_test_epoch": best_test_epoch,
                "model_time_min": model_time_s / 60,
                "overall_elapsed_min": overall_elapsed_s / 60
            }

            fold_model_results.append(model_result)
            all_results.append(model_result)


        ensemble_result = {
            "fold": fold,
            "model": "ensemble",
            "best_train_r2": None,
            "best_train_epoch": None,
            "best_test_epoch": None,
            "model_time_min": None,
            "overall_elapsed_min": (time.perf_counter() - overall_start) / 60
        }

        all_results.append(ensemble_result)

        # Save all models and scaler for this fold
        all_fold_models.append({
            "fold": fold,
            "X_scaler": X_scaler,
            "train_id": train_id,
            "test_id": test_id,
            "y_test": y_test_normalized,
            "models": [m.state_dict() for m in ensemble_models],
            "model_results": fold_model_results
        })

    # Save CSV summary for this dropout rate
    stage_results_path = (results_path /f"kfold_ALdata_results_p{dropout_p:.3f}.csv")
    pd.DataFrame(all_results).to_csv(stage_results_path, index=False)

    # Save all folds, all scalers, all models
    ensemble_save_path = (df_path /f"EM_kfold_ALdata_p{dropout_p:.3f}.pth")

    torch.save(
        {
            "dropout_p": dropout_p,
            "n_splits": 5,
            "N_ENSEMBLE": N_ENSEMBLE,
            "input_size": input_size,
            "models_by_fold": all_fold_models,
            "all_results": all_results
        },
        ensemble_save_path
    )





