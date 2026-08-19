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
# ------------------ Trainin Loop ------------------------------
# ==============================================================

def train(model, train_loader, test_loader, epochs=1000, lr=1e-3, optimizers=None, opt_kwargs=None, tag="", scheduler_kind="plateau", scheduler_kwargs=None, min_epochs=1, patience=5, print_every=100): 
    
    #target_train_r2=0.995, if it is needed, put it next to "def train" parameters, and active the last rows
    
    criterion = nn.MSELoss()
    opt_kwargs = opt_kwargs or {}
    optimizer = optimizers(model.parameters(), **opt_kwargs)

    
    scheduler_kwargs = {}

    sched = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=scheduler_kwargs.get("factor", 0.5),
        patience=scheduler_kwargs.get("patience", 20),
        cooldown=scheduler_kwargs.get("cooldown", 5),
        min_lr=scheduler_kwargs.get("min_lr", 1e-6),
        threshold=scheduler_kwargs.get("threshold", 1e-4)
    )

    best_state = deepcopy(model.state_dict())

    best_train_r2 = -np.inf
    best_train_epoch = 0

    best_test_r2 = -np.inf
    best_test_epoch = 0

    history = []
    hit_count = 0
    elapsed = 0.0

    for epoch in range(1, epochs + 1):

        t_epoch_start = time.perf_counter()

        # ======================
        # Train
        # ======================
        model.train()

        train_loss = 0.0
        y_train_true_all = []
        y_train_pred_all = []

        for xb, yb in train_loader:
            xb = xb.float()
            yb = yb.float().view(-1, 1)

            optimizer.zero_grad()
            pred = model(xb)

            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            # collect predictions from the same forward pass
            y_train_true_all.append(yb.detach().cpu().numpy())
            y_train_pred_all.append(pred.detach().cpu().numpy())

        y_train_true = np.concatenate(y_train_true_all).ravel()
        y_train_pred = np.concatenate(y_train_pred_all).ravel()

        train_r2 = r2_score(y_train_true, y_train_pred)

        # ======================
        # Test 
        # ======================
        model.eval()

        test_loss = 0.0
        y_test_true_all = []
        y_test_pred_all = []

        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.float()
                yb = yb.float().view(-1, 1)

                pred = model(xb)
                loss = criterion(pred, yb)

                test_loss += loss.item()

                y_test_true_all.append(yb.cpu().numpy())
                y_test_pred_all.append(pred.cpu().numpy())

        y_test_true = np.concatenate(y_test_true_all).ravel()
        y_test_pred = np.concatenate(y_test_pred_all).ravel()

        test_r2 = r2_score(y_test_true, y_test_pred)

        # ======================
        # Best model tracking
        # ======================
        if train_r2 > best_train_r2:
            best_train_r2 = train_r2
            best_train_epoch = epoch
            best_state = deepcopy(model.state_dict())

        if test_r2 > best_test_r2:
            best_test_r2 = test_r2
            best_test_epoch = epoch

        sched.step(train_r2)

        epoch_time_s = time.perf_counter() - t_epoch_start
        elapsed += epoch_time_s

        current_lr = optimizer.param_groups[0]["lr"]
        
        train_loss = train_loss / len(train_loader)
        test_loss = test_loss / len(test_loader)
        
        history.append({
            "epoch": epoch,
            "train_r2": float(train_r2),
            "test_r2": float(test_r2),
            "lr": float(current_lr),
            "train_loss": float(train_loss),
            "test_loss": float(test_loss),
            "epoch_time_s": float(epoch_time_s),
            "elapsed_time_s": float(elapsed)
        })

        if epoch % print_every == 0:
            print(
                f"[{tag}] Epoch {epoch} | "
                f"train loss {train_loss:.5f} | "
                f"train R² {train_r2:.4f}"
            )

        # if epoch >= min_epochs:
        #     if train_r2 >= target_train_r2:
        #         hit_count += 1
        #     else:
        #         hit_count = 0

        #     if hit_count >= patience:
        #         print(
        #             f"[{tag}] Stopping: train R² >= {target_train_r2} "
        #             f"for {patience} consecutive epochs, epoch={epoch}."
        #         )
        #         break

    model.load_state_dict(best_state)

    return best_train_r2, best_train_epoch, best_test_r2, best_test_epoch, history

#=========================================================================================================================
# --------------------------------------------------- Main Script --------------------------------------------------------
#=========================================================================================================================

df_path = df_path / "Knee_Connection_Output_red.csv"
df = pd.read_csv(df_path)

all_stage_results = []

OPTIMIZERS = {
    "Adagrad": (optim.Adagrad, {"lr": 1e-3, "eps": 1e-10}),
    "RMSprop": (optim.RMSprop, {"lr": 1e-3, "alpha": 0.99, "eps": 1e-8, "momentum": 0.0, "centered": False}),
    "AdamW":   (optim.AdamW,   {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 1e-2}),
    "Adam":    (optim.Adam,    {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8}),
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

X_train, X_test, y_train, y_test, train_id, test_id, X_scaler = preprocess_data_regression(df, test_size=0.2)

y_train_normalized = y_train.ravel()
y_test_normalized = y_test.ravel()

train_ds = ConnectionDataset(X_train, y_train_normalized)
test_ds  = ConnectionDataset(X_test, y_test_normalized)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False)


for optimer_name, (optimizers, opt_kwargs) in OPTIMIZERS.items():
    tag = f"{optimer_name}"

    model = Helper.RegressionModel(input_size=X_train.shape[1], dropout_p=0.1)
    
    
    best_train_r2, best_train_epoch, best_val_r2, best_val_epoch, best_test_r2, best_test_epoch, history = train(model,
                            train_loader=train_loader,
                            test_loader=test_loader,
                            epochs=1000, lr=0.001, optimizers=optimizers, opt_kwargs=opt_kwargs, tag=tag,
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
    
    curve_csv_path = (results_path /f"Model_tracking_info-optimizers.csv") 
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
    
    stage_results_path = (results_path / f"r2_results-optimizers.csv")
    pd.DataFrame(all_results).to_csv(stage_results_path, index=False)
    save_path = (results_path /f"model-optimizers.pth")
    
    torch.save(
    {
        "models": [model.state_dict()],
        "X_scaler": X_scaler,
    }, save_path)





