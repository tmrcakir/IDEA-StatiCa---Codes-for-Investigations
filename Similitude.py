import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path



def similitude(features):
    # per-row scale
    profile_scale = (100 / features["h_x"])

    # Profiles factor by 0
    features["Gamma"] = features["Gamma"] * profile_scale**0
    features["fy_x"] = features["fy_x"] * profile_scale**0
    features["fy_y"] = features["fy_y"] * profile_scale**0
    features["M_contribution"] = features["M_contribution"] * profile_scale**0
    features["V_contribution"] = features["V_contribution"] * profile_scale**0


    # Profiles factor by 1
    features["h_x"] = features["h_x"] * profile_scale
    features["b_x"] = features["b_x"] * profile_scale
    features["tw_x"] = features["tw_x"] * profile_scale
    features["tf_x"] = features["tf_x"] * profile_scale
    features["h_y"] = features["h_y"] * profile_scale
    features["b_y"] = features["b_y"] * profile_scale
    features["tw_y"] = features["tw_y"] * profile_scale
    features["tf_y"] = features["tf_y"] * profile_scale
    features["t_stiffc"] = features["t_stiffc"] * profile_scale
    features["h_wid"] = features["h_wid"] * profile_scale
    features["b_wid"] = features["b_wid"] * profile_scale
    features["d_wid"] = features["d_wid"] * profile_scale
    features["t_fwid"] = features["t_fwid"] * profile_scale
    features["t_wwid"] = features["t_wwid"] * profile_scale
    features["t_stiffb"] = features["t_stiffb"] * profile_scale
    features["Offset"] = features["Offset"] * profile_scale
    features["Offset_Idea"] = features["Offset_Idea"] * profile_scale
    # features["target"] = features["target"] * profile_scale

    # Profiles factor by 2
    features["A_x"] = features["A_x"] * profile_scale**2
    features["Av_x"] = features["Av_x"] * profile_scale**2
    features["Vpl_x"] = features["Vpl_x"] * profile_scale**2
    features["A_y"] = features["A_y"] * profile_scale**2
    features["Av_y"] = features["Av_y"] * profile_scale**2
    features["Vpl_y"] = features["Vpl_y"] * profile_scale**2
    features["V"] = features["V"] * profile_scale**2
    features["V_Rd"] = features["V_Rd"] * profile_scale**2
 

    # Profiles factor by 3
    features["Wely_x"] = features["Wely_x"] * profile_scale**3
    features["Wply_x"] = features["Wply_x"] * profile_scale**3
    features["Mpl_x"] = features["Mpl_x"] * profile_scale**3
    features["Wely_y"] = features["Wely_y"] * profile_scale**3
    features["Wply_y"] = features["Wply_y"] * profile_scale**3
    features["Mpl_y"] = features["Mpl_y"] * profile_scale**3
    features["M"] = features["M"] * profile_scale**3
    features["M_Rd"] = features["M_Rd"] * profile_scale**3


    # Profiles factor by 4
    features["Iy_x"] = features["Iy_x"] * profile_scale**4
    features["Iy_y"] = features["Iy_y"] * profile_scale**4

    features_scaled_down = features
    return features_scaled_down

