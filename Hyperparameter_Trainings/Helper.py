import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from utils import preprocess_data_regression, ConnectionDataset, get_feature_names
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from copy import deepcopy
import time

from Settings import Directory, Plotting_Parameters
directory = Directory()
plot_params = Plotting_Parameters()

# ==============================================================
# ------------------- Hyperparameters -------------------------
# ==============================================================

def get_activation(name: str):
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "leakyrelu":
        return nn.LeakyReLU()  
    if name == "elu":
        return nn.ELU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    # fallback
    return nn.ReLU()

# ==============================================================
# ------------------- DNN Architecture -------------------------
# ==============================================================

# -------------------------------------------------------------------------------------------------------------------
# NOTE:
# Batch Normalization was only used for Best model training becuase of Hyperparameter studies. 
# For Ensemble Method investigations, Batchsize is always taken constast value, so the BatchNorm layers was not used
#--------------------------------------------------------------------------------------------------------------------


class RegressionModel(nn.Module):
    def __init__(self, input_size, dropout_p=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 16)
        self.fc5 = nn.Linear(16, 8)
        self.fc6 = nn.Linear(8, 1)

        # self.bn1 = nn.BatchNorm1d(128)
        # self.bn2 = nn.BatchNorm1d(64)
        # self.bn3 = nn.BatchNorm1d(32)
        # self.bn4 = nn.BatchNorm1d(16)
        # self.bn5 = nn.BatchNorm1d(8)

        self.gelu = nn.GELU()
        self.do1 = nn.Dropout(dropout_p)
        self.do2 = nn.Dropout(dropout_p)
        self.do3 = nn.Dropout(dropout_p)
        self.do4 = nn.Dropout(dropout_p)
        self.do5 = nn.Dropout(dropout_p)

    # def forward(self, x):
    #     x = self.do1(self.gelu(self.bn1(self.fc1(x))))
    #     x = self.do2(self.gelu(self.bn2(self.fc2(x))))
    #     x = self.do3(self.gelu(self.bn3(self.fc3(x))))
    #     x = self.do4(self.gelu(self.bn4(self.fc4(x))))
    #     x = self.do5(self.gelu(self.bn5(self.fc5(x))))
    #     x = self.fc6(x)
    #     return x
    
    def forward(self, x):
        x = self.do1(self.gelu(self.fc1(x)))
        x = self.do2(self.gelu(self.fc2(x)))
        x = self.do3(self.gelu(self.fc3(x)))
        x = self.do4(self.gelu(self.fc4(x)))
        x = self.do5(self.gelu(self.fc5(x)))
        x = self.fc6(x)
        return x


#====================================================
# ---- Mean & Std for NN Models (Ensemble Method) ---
#====================================================

def ensemble_predict(models, X):
    preds = []
    for m in models:
        m.eval()
        with torch.no_grad():
            preds.append(m(X).cpu().numpy().flatten())
    preds = np.vstack(preds)
    return preds.mean(axis=0), preds.std(axis=0), preds

def load_ensemble(pth_path, input_size, dropout_p=0.0, device="cpu"):
    loading = torch.load(pth_path, map_location=device)
    state_dicts = loading["models"]
    X_scaler = loading["X_scaler"]

    models = []
    for sd in state_dicts:
        m = RegressionModel(input_size=input_size, dropout_p=dropout_p).to(device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models, X_scaler


def load_kfold_ensembles(pth_path, device="cpu"):
    checkpoint = torch.load(pth_path, map_location=device)

    input_size = checkpoint["input_size"]
    dropout_p = checkpoint["dropout_p"]

    folds = []

    for fold_data in checkpoint["models_by_fold"]:

        fold = fold_data["fold"]
        scaler = fold_data["X_scaler"]
        state_dicts = fold_data["models"]

        models = []

        for sd in state_dicts:
            model = RegressionModel(
                input_size=input_size,
                dropout_p=dropout_p
            ).to(device)

            model.load_state_dict(sd)
            model.eval()
            models.append(model)

        folds.append({
            "fold": fold,
            "models": models,
            "scaler": scaler,
            "test_id": fold_data["test_id"],
            "y_test": fold_data["y_test"],
            "fold_ensemble_r2": fold_data["fold_ensemble_r2"]
        })

    return folds, checkpoint

# ==============================================================
# ------------------ Monte Carlo Dropout -----------------------
# ==============================================================

def mc_dropout_predictions(model, loader, T=100, device="cpu", return_samples=False):
    model.to(device)
    model.train()  # keep dropout ON for stochastic passes
    preds_T = []

    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.eval()

    with torch.no_grad():
        for _ in range(T):
            run = []
            for xb, _ in loader:
                xb = xb.float().to(device)
                out = model(xb).squeeze(1).cpu().numpy()
                run.append(out)
            preds_T.append(np.concatenate(run))

    preds_T = np.stack(preds_T, axis=0)  # (T, N)

    if return_samples:
        return preds_T

    mean = preds_T.mean(axis=0)
    std  = preds_T.std(axis=0, ddof=1)
    return mean, std, preds_T

# ==============================================================
# ------------------ Trainin Loop ------------------------------
# ==============================================================

def train(model, train_loader, test_loader, epochs=1000, lr=1e-3, tag="", scheduler_kind="plateau", scheduler_kwargs=None, min_epochs=1, patience=5, print_every=100): 
    
    #target_train_r2=0.995, if it is needed, put it next to "def train" parameters, and active the last rows
    
    criterion = nn.MSELoss()
    opt = optim.Adam(model.parameters(), lr=lr)

    
    scheduler_kwargs = {}

    sched = optim.lr_scheduler.ReduceLROnPlateau(
        opt,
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

            opt.zero_grad()
            pred = model(xb)

            loss = criterion(pred, yb)
            loss.backward()
            opt.step()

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

        current_lr = opt.param_groups[0]["lr"]
        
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

# ==============================================================
# ------------ Interaction Curve For Single Model --------------
# ==============================================================

def get_MV_interaction_prediction(x_profile, model, scaler_x, feature_names, n_predictions=40, device="cpu"):
    model.to(device)
    model.eval()

    # 1) Start from a ONE-ROW DataFrame WITH THE SAME COLUMNS (and order) as training
    x_profile_features = x_profile[feature_names].to_numpy().astype(np.float32)
    x_profile_features = x_profile_features.reshape(1,-1)

    # 2) Build normalized sweep for contributions
    M_contribution = np.linspace(1, 0, n_predictions)
    V_contribution = np.linspace(0, 1, n_predictions)

    V_cont = V_contribution / np.sqrt(M_contribution**2 + V_contribution**2)
    M_cont = M_contribution / np.sqrt(M_contribution**2 + V_contribution**2)

    targets_predicted_similitude = np.zeros(n_predictions)
    V_cont_index = feature_names.index('V_contribution')
    M_cont_index = feature_names.index('M_contribution')
    

    for i in range(n_predictions):
        x_profile_features[0, V_cont_index] = V_cont[i]
        x_profile_features[0, M_cont_index] = M_cont[i]
        x_std = scaler_x.transform(x_profile_features)
        xb = torch.from_numpy(x_std).float()
        with torch.no_grad():
            targets_predicted_similitude[i] = model(xb).cpu().numpy().item()
            
    Mpl_y = x_profile['Mpl_y'] 
    Vpl_y = x_profile['Vpl_y']

    M_Rd_pred_conn = np.zeros(len(M_cont))
    V_Rd_pred_conn = np.zeros(len(V_cont))
    for i in range(len(M_cont)):
        M_Rd_pred_conn[i] = targets_predicted_similitude[i] * Mpl_y * M_cont[i]
        V_Rd_pred_conn[i] = targets_predicted_similitude[i] * Vpl_y * V_cont[i]

    return M_Rd_pred_conn, V_Rd_pred_conn, targets_predicted_similitude

# ==============================================================
# - Interaction Curve For Single Model with Similitude Scaling - 
# ==============================================================

def get_MV_interaction_prediction_similitude(x_profile, x_profile_scaled, model, scaler_x, feature_names, n_predictions=40, device="cpu"):

    model.to(device)
    model.eval()

    # 1) Start from a ONE-ROW DataFrame WITH THE SAME COLUMNS (and order) as training
    x_profile_features = x_profile_scaled[feature_names].to_numpy().astype(np.float32)
    x_profile_features = x_profile_features.reshape(1,-1)

    # 2) Build normalized sweep for contributions
    M_contribution = np.linspace(1, 0, n_predictions)
    V_contribution = np.linspace(0, 1, n_predictions)

    V_cont = V_contribution / np.sqrt(M_contribution**2 + V_contribution**2)
    M_cont = M_contribution / np.sqrt(M_contribution**2 + V_contribution**2)

    targets_predicted_similitude = np.zeros(n_predictions)
    V_cont_index = feature_names.index('V_contribution')
    M_cont_index = feature_names.index('M_contribution')
    

    for i in range(n_predictions):
        x_profile_features[0, V_cont_index] = V_cont[i]
        x_profile_features[0, M_cont_index] = M_cont[i]
        x_std = scaler_x.transform(x_profile_features)
        xb = torch.from_numpy(x_std).float()
        with torch.no_grad():
            targets_predicted_similitude[i] = model(xb).cpu().numpy().item()
            
    Mpl_y = x_profile['Mpl_y'] 
    Vpl_y = x_profile['Vpl_y']

    M_Rd_pred_conn = np.zeros(len(M_cont))
    V_Rd_pred_conn = np.zeros(len(V_cont))
    for i in range(len(M_cont)):
        M_Rd_pred_conn[i] = targets_predicted_similitude[i] * Mpl_y * M_cont[i]
        V_Rd_pred_conn[i] = targets_predicted_similitude[i] * Vpl_y * V_cont[i]

    return M_Rd_pred_conn, V_Rd_pred_conn, targets_predicted_similitude, M_cont, V_cont

# ==============================================================
# ---------------- Interaction Curve For EM --------------------
# ==============================================================

def get_MV_interaction_prediction_EM(x_profile, x_profile_scaled, models, scaler_x, feature_names, n_predictions=40, device="cpu"):


    for m in models:
        m.to(device)
        m.eval()

    # 1) Start from a ONE-ROW DataFrame WITH THE SAME COLUMNS (and order) as training
    x_profile_features = x_profile_scaled[feature_names].to_numpy().astype(np.float32)
    x_profile_features = x_profile_features.reshape(1,-1)

    # 2) Build normalized sweep for contributions
    M_contribution = np.linspace(1, 0, n_predictions)
    V_contribution = np.linspace(0, 1, n_predictions)

    
    V_cont = V_contribution / np.sqrt(M_contribution**2 + V_contribution**2)
    M_cont = M_contribution / np.sqrt(M_contribution**2 + V_contribution**2)

    

    n_models = len(models)
    
    targets_predicted_similitude = np.zeros(n_predictions)
    targets_mean  = np.zeros(n_predictions)
    targets_std  = np.zeros(n_predictions)
    
    
    preds_conn = np.zeros((n_models, n_predictions))
    

    V_cont_index = feature_names.index('V_contribution')
    M_cont_index = feature_names.index('M_contribution')
    
    

    for i in range(n_predictions):
        x_profile_features[0, V_cont_index] = V_cont[i]
        x_profile_features[0, M_cont_index] = M_cont[i]
        x_std = scaler_x.transform(x_profile_features)
        xb = torch.from_numpy(x_std).float()
        with torch.no_grad():
            mu, sd, prds = ensemble_predict(models, xb)
            targets_predicted_similitude[i] = float(mu[0])
            # targets_predicted_similitude[i] = model(xb).cpu().numpy().item()
        
        targets_mean[i] = float(mu[0])
        targets_std[i]  = float(sd[0])
        preds_conn[:, i] = prds[:, 0]
        

    # 6) convert to normal units using the ORIGINAL (normal-scale) strengths
    Mpl_y = x_profile['Mpl_y'] 
    Vpl_y = x_profile['Vpl_y']

    M_Rd_pred_conn = np.zeros(len(M_cont))
    V_Rd_pred_conn = np.zeros(len(V_cont))
    
    for i in range(len(M_cont)):
        M_Rd_pred_conn[i] = targets_predicted_similitude[i] * Mpl_y * M_cont[i]
        V_Rd_pred_conn[i] = targets_predicted_similitude[i] * Vpl_y * V_cont[i]
    
        
    return M_Rd_pred_conn, V_Rd_pred_conn, targets_predicted_similitude, targets_mean, targets_std, preds_conn, M_cont, V_cont

def compute_gradients(model, input_data):
    model.eval()
    device = next(model.parameters()).device

    input_tensor = torch.as_tensor(np.asarray(input_data), dtype=torch.float32, device=device).clone().detach().requires_grad_(True)
    output = model(input_tensor)
    grads = torch.autograd.grad(outputs=output, inputs=input_tensor, grad_outputs=torch.ones_like(output), retain_graph=False)[0]

    return grads.detach().cpu().numpy()

