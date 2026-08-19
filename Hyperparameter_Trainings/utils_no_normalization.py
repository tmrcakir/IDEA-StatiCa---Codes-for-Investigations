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


def preprocess_data_regression(df, test_size):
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
    X_train, X_test, y_train, y_test, train_id, test_id = train_test_split(X, y, idx, test_size=test_size, random_state=42)
    
    # Fit the StandardScaler on the training set
    # X_scaler = StandardScaler()
    # X_train = X_scaler.fit_transform(X_train)
    # Apply the scaler to validation and test sets using the statistics from the training set
    # X_test = X_scaler.transform(X_test)
    
    # y_scaler = StandardScaler()
    # y_train = y_scaler.fit_transform(y_train)
    # y_test = y_scaler.transform(y_test)
    
    # return X_train, X_test, y_train, y_test, train_id, test_id, X_scaler
    return X_train, X_test, y_train, y_test, train_id, test_id
    # return X_norm, y, X_scaler


class ConnectionDataset(Dataset):
    def __init__(self, X, y):
        
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


