# -*- coding: utf-8 -*-
"""
Created on Fri Feb  2 09:39:00 2024

@author: gmorena
"""
import pandas as pd
import numpy as np
import itertools
import math
import random
from pathlib import Path

# Load geometric data
data_path= Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\04-Active_Learning\00-Data_Generation\01-Input\02-Knee_stiffnerc_no_widener\C5_Geometrie.xlsx")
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
profile_comb = profile_comb.query('b_y <= b_x and b_y >= b_x * 0.8 and fy_x == fy_y and Mpl_y >= 0.8 * Mpl_x and Mpl_y <= 1.2 * Mpl_x')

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

# t_wid = [10, 12, 15, 18, 20, 22, 25]
# new_data['t_stiff'] = new_data['tw_x'].apply(lambda y: min(t_wid, key=lambda x: abs(x - y)))

wid = [0]
comb = list(itertools.product(new_data.values.tolist(), wid))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*new_data.columns, 'h_wid'])
comb = list(itertools.product(new_data.values.tolist(), wid))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*new_data.columns, 'b_wid'])
comb = list(itertools.product(new_data.values.tolist(), wid))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*new_data.columns, 'd_wid'])
comb = list(itertools.product(new_data.values.tolist(), wid))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*new_data.columns, 't_fwid'])
comb = list(itertools.product(new_data.values.tolist(), wid))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*new_data.columns, 't_wwid'])
comb = list(itertools.product(new_data.values.tolist(), wid))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*new_data.columns, 't_stiffb'])

# offset = [random.randint(0, 300) for _ in range(3)]
offset =[0]
comb = list(itertools.product(new_data.values.tolist(), offset))
new_data = pd.DataFrame([[*old_row, new_value] for old_row, new_value in comb], 
                        columns=[*new_data.columns, 'Offset'])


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
excel_path = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\04-Active_Learning\00-Data_Generation\01-Input\02-Knee_stiffnerc_no_widener\Knee_parallel_I_Input_stiffc-0.xlsx")
new_data.to_excel(excel_path, index=False)


# new_data.to_excel('Knee_parallel_I_Input_full.xlsx', index=False)
