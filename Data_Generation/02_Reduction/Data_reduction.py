import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import math
import seaborn as sns

from sklearn.metrics import r2_score

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader


# -----------------------------------------
#  Data
# -----------------------------------------

# import raw data set
df_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\03-Active_Learning\00-Data_Generation\02_Reduction\Data_Q4")
df        = pd.read_parquet(df_path / "Knee_I_Input_rest.parquet")


# print shape
df.shape


# -----------------------------------------
# Sobol Sampling Method
# -----------------------------------------

features = ["A_x", "Iy_x", "Wely_x", "Wply_x", "fy_x", # "Profile x",
            "A_y", "Iy_y", "Wely_y", "Wply_y", "fy_y", # "Profile y",
            "Gamma", "Offset",
            "h_wid", "b_wid", "d_wid", "t_fwid", "t_wwid", 
            "t_stiffc", # "t_stiffb", 
            "V", "M"]


from scipy.stats.qmc import Sobol

# Your existing dataset
# df = ...  # pandas DataFrame
N = len(df)

# How many samples do you want?
n_samples = 7339  # e.g. size of training set

# D Sobol sampler
sampler = Sobol(d=len(features), scramble=True)

# Sobol requires numbers like 2^m for random_base2
import math
m = math.ceil(math.log2(n_samples))

# Generate 2^m samples, then keep the first n_samples
u = sampler.random_base2(m=m)[:n_samples, 0]  # shape (n_samples,)

# Map to indices 0..N-1
idx = np.floor(u * N).astype(int)

# Make indices unique (optional but usually a good idea)
idx = np.unique(idx)

# All positional indices
all_idx = np.arange(N)

# Indices NOT selected by Sobol
rest_idx = np.setdiff1d(all_idx, idx)

# If uniqueness reduced the count and you strictly need n_samples,
# you can oversample or pad with random picks. For now we just use what we have:
df_reduced = df.iloc[idx].reset_index(drop=True)

# -----------------------------------------
# save the "reduced" data
# -----------------------------------------

df_reduced_output = df_path / "Knee_I_Input_reduced.csv"
df_reduced.to_csv(df_reduced_output, index = True)


# -----------------------------------------
# save the "rest" data
# -----------------------------------------

# Drop the selected indices from the original df
df_rest = df.iloc[rest_idx].reset_index(drop=True)

# Save the rest data
df_rest_output = df_path / "Knee_I_Input_rest.parquet"
df_rest.to_parquet(df_rest_output, index=False)










