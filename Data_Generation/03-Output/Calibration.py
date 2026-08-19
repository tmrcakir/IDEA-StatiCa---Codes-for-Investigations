import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import math




df_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\03-Active_Learning\00-Data_Generation\03-Output\Knee_I_Input_reduced-offset.xlsx")

df = pd.read_excel(df_path)

degree15 = 0.261799
degree30 = 0.523599
degree45 = 0.785398
tan15 = np.tan(degree15)

print(df["Gamma"].unique())

def calc_new_offset(row):
    gamma = row["Gamma"]
    offset = row["Offset"]
    h_x = row["h_x"]

    if np.isclose(gamma, degree15, atol=1e-6):
        return offset + h_x * np.tan(gamma)

    elif np.isclose(gamma, degree30, atol=1e-6):
        return offset + h_x * tan15 * (gamma / degree15) - h_x * tan15 ** 2

    elif np.isclose(gamma, degree45, atol=1e-6):
        return offset + h_x * tan15 * (gamma / degree15) - h_x * tan15 ** 2 - h_x * tan15 ** 3

    else:
        return offset

df["Offset"] = df.apply(calc_new_offset, axis=1)

out_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\03-Active_Learning\00-Data_Generation\03-Output\Knee_I_Input_reduced_calibrated.xlsx")

df.to_excel(out_path, index=False)

