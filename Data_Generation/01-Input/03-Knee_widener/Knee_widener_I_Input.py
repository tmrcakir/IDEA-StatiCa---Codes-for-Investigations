# -*- coding: utf-8 -*-
"""
Created on Fri Feb  2 09:39:00 2024

@author: gmorena
"""

import itertools
import numpy as np
import pandas as pd
import math
import random
from pathlib import Path

# Load geometric data
data_path= Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\04-Active_Learning\00-Data_Generation\01-Input\03-Knee_widener\C5_Geometrie.xlsx")
c5 = pd.read_excel(data_path)
geometry_profile = c5.iloc[:, list(range(5)) + [15] + [16] + [20] + [21] + [23]]

# All steel grades
steel_grades = ['S 235', 'S 275','S 355','S 450']
tau = {grade: value / math.sqrt(3) for grade, value in zip(steel_grades, [235, 275, 355, 450])}
fy = {grade: value for grade, value in zip(steel_grades, [235, 275, 355, 450])}

# Inclination of the beam
gamma = np.arange(0, math.radians(45) + math.radians(15), math.radians(15))

# Generate combinations of profiles and steel grades
comb = list(itertools.product(geometry_profile.values.tolist(), steel_grades))
profile = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                       columns=[*geometry_profile.columns, 'Steel grade'])
profile['fy'] = profile['Steel grade'].map(fy)
profile['tau'] = profile['Steel grade'].map(tau)
profile['Vpl'] = profile['Av'] * profile['tau'] / 1000
profile['Mpl'] = profile['Wply'] * profile['fy'] / 1000000

# Generate combinations of beams and columns
profile_comb = pd.merge(profile.assign(key=0), profile.assign(key=0), on='key').drop('key', axis=1)
profile_comb = profile_comb.query('fy_x == fy_y and b_y <= b_x and b_y >= b_x * 0.8 and Mpl_y >= 0.8 * Mpl_x and Mpl_y <= 1.2 * Mpl_x')
# countHEA = profile_comb[profile_comb['Profile_x'].str.contains('HEA', na=False)].shape[0]
# countHEB = profile_comb[profile_comb['Profile_x'].str.contains('HEB', na=False)].shape[0]
# countIPE = profile_comb[profile_comb['Profile_x'].str.contains('IPE', na=False)].shape[0]

# Generate combinations of profiles, inclinations, offsets, stiffener thickness, and contributions
comb = list(itertools.product(profile_comb.values.tolist(), gamma))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*profile_comb.columns, 'Gamma'])

t_wid = [1, 2]
comb = list(itertools.product(new_data.values.tolist(), t_wid))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*new_data.columns, 't_stiffc'])
t_wid = [10, 12, 15, 18, 20, 22, 25]
for i in range(len(new_data)):
    new_data.at[i, 't_stiffc'] = random.choice(t_wid)
# new_data = new_data.drop_duplicates()
# new_data['t_stiff'] = new_data['tw_x'].apply(lambda y: min(t_wid, key=lambda x: abs(x - y)))

new_data = pd.DataFrame(np.repeat(new_data.values, 2, axis=0), columns=new_data.columns)
factor = [1/2, 2/3]*len(new_data)
new_data['h_wid'] = new_data['h_y'] * factor[:len(new_data)]

new_data = pd.DataFrame(np.repeat(new_data.values, 4, axis=0), columns=new_data.columns)
factor = [1, 4/3, 3/2, 5/3]*len(new_data)
new_data['b_wid'] = new_data['h_wid'] * factor[:len(new_data)]

new_data['d_wid'] = new_data['b_y']

t_wid = [10, 12, 15, 18, 20, 22, 25]
new_data['t_fwid'] = new_data['tf_y'].apply(lambda y: min(t_wid, key=lambda x: abs(x - y)))
new_data['t_wwid'] = new_data['tw_y'].apply(lambda y: min(t_wid, key=lambda x: abs(x - y)))

stiffb = [0]
comb = list(itertools.product(new_data.values.tolist(), stiffb))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*new_data.columns, 't_stiffb'])
offset = [1, 2, 3]
comb = list(itertools.product(new_data.values.tolist(), offset))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*new_data.columns, 'Offset'])
for i in range(len(new_data)):
    new_data.at[i, 'Offset'] = random.randint(0, 300)
    
# Generate contributions
n = 15
rows_repeated = []
for index, row in new_data.iterrows():
    repeated_row = pd.concat([row] * n, axis=1, ignore_index=True).transpose()
    rows_repeated.extend([repeated_row])
new_data = pd.concat(rows_repeated, ignore_index=True)

contribution = {'M_contribution': np.linspace(1, 0, n),
                'V_contribution': np.linspace(0, 1, n)}
contribution = pd.DataFrame(contribution)
contribution = pd.concat([contribution]*(round(len(new_data)/n)))
contribution = contribution.reset_index(drop=True)
new_data = new_data.reset_index(drop=True)
new_data = pd.concat([new_data, contribution], axis=1)

# Define the loads:
new_data['Mmax'] = new_data[['Mpl_x', 'Mpl_y']].max(axis=1)
new_data['Vmax'] = new_data[['Vpl_x', 'Vpl_y']].max(axis=1)
# new_data['Omega'] = (new_data['Vmax']**2+new_data['Mmax']**2)**0.5
new_data['M'] = new_data['M_contribution'] * new_data['Mmax']
new_data['V'] = new_data['V_contribution'] * new_data['Vmax']

new_data = new_data.drop(columns=['M_contribution','V_contribution','Mmax','Vmax'])
# new_data.to_parquet('Knee_widener_I_Input_full_M+V-.parquet')

# df=new_data
# np.random.seed(42)
# perc = 0.7
# remove_n = int(perc * len(df))
# drop_indices = np.random.choice(df.index, remove_n, replace=False)
# x_train = df.drop(drop_indices)
# x_train = x_train.sort_index()
# x_train.reset_index(drop=True, inplace=True)
# # x_train.to_excel('Knee_widener_I_Input_red_M+V-.xlsx', index=False)


# excel_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\04-Active_Learning\00-Data_Generation\01-Input\03-Knee_widener\Knee_widener_I_Input.xlsx")
# new_data.to_excel(excel_path, index=False)
parquet_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\04-Active_Learning\00-Data_Generation\01-Input\03-Knee_widener\Knee_widener_I_Input.parquet")
new_data.to_parquet(parquet_path, index=False)
