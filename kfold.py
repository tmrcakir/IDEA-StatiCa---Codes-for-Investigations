import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import matplotlib.pyplot as plt

from torch import optim
from torch.utils.data import Dataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


    
Features = [ "A_x", "Iy_x", "Wely_x", "Wply_x", "fy_x", # "Profile x", 
                "A_y", "Iy_y", "Wely_y", "Wply_y", "fy_y", # "Profile y", 
                "Gamma", "Offset",
                "h_wid", "b_wid", "d_wid", "t_fwid", "t_wwid", 
                "t_stiffc", # "t_stiffb", 
                "V_contribution", "M_contribution"]
    # categorical_column = 'Concrete_Grade'

def get_feature_names():
    return Features


def preprocess_data_regression(df):
    """
    Preprocess the dataset for regression tasks:
    - Splits data into training, validation, and test sets.
    - Standardizes numerical features using statistics from the training set.

    Args:
        df (pd.DataFrame): Input dataset.
        val_size (float): Proportion of the dataset used for validation.
        test_size (float): Proportion of the dataset used for testing.

    Returns:
        X_train, X_test (np.ndarray): Preprocessed feature arrays.
        y_train, y_test (pd.Series): Target arrays.
        scaler (StandardScaler): Fitted scaler for numerical columns.
    """
    target = ["target"]
    
    features = [ "A_x", "Iy_x", "Wely_x", "Wply_x", "fy_x", # "Profile x",
                "A_y", "Iy_y", "Wely_y", "Wply_y", "fy_y", # "Profile y",
                "Gamma", "Offset",
                "h_wid", "b_wid", "d_wid", "t_fwid", "t_wwid", 
                "t_stiffc", # "t_stiffb", 
                "V_contribution", "M_contribution"]
    # categorical_column = 'Concrete_Grade'

    # Separate the target and features
    X = df[features]
    y = df[target].to_numpy().reshape(-1, 1)
    idx = df.index.to_numpy()
    
    # Identify numerical columns (exclude the categorical column)
    # numerical_columns = X.columns.drop([categorical_column])
    # Split into training, validation, and test sets before applying transformations
    # X_train, X_test, y_train, y_test, train_id, test_id = train_test_split(X, y, idx, test_size=test_size)
    
    # Fit the StandardScaler on the training set
    # X_scaler = StandardScaler()
    # X_train = X_scaler.fit_transform(X_train)
    # # X_stand = X_scaler.fit_transform(X)
    # # Apply the scaler to validation and test sets using the statistics from the training set
    # X_test = X_scaler.transform(X_test)
    
    # y_scaler = StandardScaler()
    # y_train = y_scaler.fit_transform(y_train)
    # y_test = y_scaler.transform(y_test)
    
    # return X_train, X_test, y_train, y_test, train_id, test_id, X_scaler
    # return X_stand, y, X_scaler
    return X, y, idx


class ConnectionDataset(Dataset):
    def __init__(self, X, y):
        
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# def prepare_data(df):
#     x_data = df[features].to_numpy().astype(np.float32)
#     x_data_std = scaler_x.fit_transform(x_data)
#     y_data = df[target].to_numpy().astype(np.float32)
    
#     ids = np.arange(len(x_data))
#     x_train, x_test, y_train, y_test, train_ids, test_ids = train_test_split(
#         x_data_std, y_data, ids, test_size = config['test_size'], random_state=42)
    
#     x_train, x_val, y_train, y_val = train_test_split(
#         x_train, y_train, test_size = config['val_size'], random_state=42)  # Added validation split
    
#     x_train, x_val, x_test = map(lambda x: torch.tensor(x, dtype=torch.float32), [x_train, x_val, x_test])
#     y_train, y_val, y_test = map(lambda y: torch.tensor(y, dtype=torch.float32), [y_train, y_val, y_test])

#     num_features = x_train.shape[1]
#     num_targets = y_train.shape[1]

#     print("Number of training samples:", x_train.shape[0])
#     print("Number of validation samples:", x_val.shape[0])
#     print("Number of testing samples:", x_test.shape[0])


