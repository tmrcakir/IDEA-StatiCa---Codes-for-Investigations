# -*- coding: utf-8 -*-
"""
Created on Wed Oct 23 15:52:16 2024

@author: gmorena & tcakir
"""

import pandas as pd
from API import IdeaConnectionClient
import math
# _____________________________________________________________________________
# TO CHANGE:
# Choose Template:
    # 0: No Stiffner, No Widner
    # 1: Stiffner in column, No widener
    # 2: Stiffner in column + Widener
    # 3: Stiffner in column + in beam + Widener
# Template = 0
# Name of Input File
InputFileName = 'Knee_I_Output_reduced.xlsx'
# Name of Output File
# OutputFileName = 'Knee_widener_I_Output_red_Q4.parquet'

OutputFileName = 'Knee_I_Output_reduced-completed.xlsx'

# _____________________________________________________________________________

# Define which quadrant of the diagram we want
Quadrant = 'Q4'

if Quadrant == 'Q1':
    a=1
elif Quadrant == 'Q4':
    a=-1

inputs = pd.read_excel(InputFileName)
outputs = inputs

conn = IdeaConnectionClient()
last_idea_name = None
    

# for i in range(5501,len(inputs)):
for i in range(0, len(inputs)):
    print('i =', i)

    # --- Decide template ---
    Template = int(inputs.at[i, 'Template'])

    if Template == 0:
        IdeaName = 'Corner.ideaCon'
    elif Template == 1:
        IdeaName = 'Corner_Stiffner.ideaCon'
    elif Template == 2:
        IdeaName = 'Corner_Stiff_Wid.ideaCon'
    elif Template == 3:
        IdeaName = 'Corner_Stiff2_Wid.ideaCon'

    # Only reopen if template (IdeaName) changed
    if IdeaName != last_idea_name:
        conn.open(IdeaName)
        last_idea_name = IdeaName


    params = {
        'Prof_c': inputs.at[i, 'Profile_x'], 'Prof_b': inputs.at[i, 'Profile_y'],
        'steel_grade': inputs.at[i, 'Steel grade_x'], 'gamma': inputs.at[i, 'Gamma'], 
        'h_wid': inputs.at[i, 'h_wid']/1000, 'b_wid': inputs.at[i, 'b_wid']/1000,
        'd_wid': inputs.at[i, 'd_wid']/1000, 't_fwid': inputs.at[i, 't_fwid']/1000,
        't_wwid': inputs.at[i, 't_wwid']/1000, 
        't_stiffc': inputs.at[i, 't_stiffc']/1000, 't_stiffb': inputs.at[i, 't_stiffb']/1000,
        'offset': inputs.at[i, 'Offset_Idea']/1000
    }
        
    conn.update_params_by_name(params)
    if not conn.params_valid():
        raise Exception("Parameters validation failed.")
        
    # In case of overload, get in the loop and increase the load:
    def overloaded(calculated):
        k=0
        while calculated == False:
            print('k =', k)
            loads = conn.get_loads()
            if inputs.at[i,'M']==0:
                inputs.at[i,'V']*=0.9
            elif inputs.at[i,'V']==0:
                inputs.at[i,'M']*=0.9
            else:
                alpha = math.atan(inputs.at[i,'V']/inputs.at[i,'M'])
                r = (inputs.at[i,'M']**2+inputs.at[i,'V']**2)**0.5
                r*=0.9
                inputs.at[i,'M'] = r*math.cos(alpha)
                inputs.at[i,'V'] = r*math.sin(alpha)
            loads[0]['forcesOnSegments'][1]['my'] = int(inputs.at[i,'M']*1000)
            loads[0]['forcesOnSegments'][1]['qz'] = a*int(inputs.at[i,'V']*1000) #!!!!
            conn.set_loads(loads)
            print('M=',loads[0]['forcesOnSegments'][1]['my'] )
            print('V=',loads[0]['forcesOnSegments'][1]['qz'] ) 
            calculated = conn.calculate()
            k=(k+1)
            if k == 100:
                break 
    # In case of underload,, get in the loop and decrease the load:
    def underloaded(applied_percentage):
        j=0
        while applied_percentage == 1:
            print('j =', j)
            print('Applied percentage =',applied_percentage)
            loads = conn.get_loads()
            if inputs.at[i,'M']==0:
                inputs.at[i,'V']*=1.1
            elif inputs.at[i,'V']==0:
                inputs.at[i,'M']*=1.1
            else:    
                alpha = math.atan(inputs.at[i,'V']/inputs.at[i,'M'])
                r = (inputs.at[i,'M']**2+inputs.at[i,'V']**2)**0.5
                r*=1.3
                inputs.at[i,'M'] = r*math.cos(alpha)
                inputs.at[i,'V'] = r*math.sin(alpha)
            loads[0]['forcesOnSegments'][1]['my'] = int(inputs.at[i,'M']*1000)
            loads[0]['forcesOnSegments'][1]['qz'] = a*int(inputs.at[i,'V']*1000) #!!!!
            conn.set_loads(loads)
            print('M=',loads[0]['forcesOnSegments'][1]['my'] )
            print('V=',loads[0]['forcesOnSegments'][1]['qz'] )    
            calculated = conn.calculate()
            if calculated == False:
                overloaded(calculated)
            
            # Get the applied loads:
            results = conn.get_results()
            loads = conn.get_loads()
            applied_percentage = results['analysis']['1']['appliedLoadPercentage']
            j=(j+1)

    loads = conn.get_loads()
    loads[0]['forcesOnSegments'][1]['my'] = int(inputs.at[i,'M']*1000)
    loads[0]['forcesOnSegments'][1]['qz'] = a*int(inputs.at[i,'V']*1000)#!!!!
    conn.set_loads(loads) 
    print('M=',loads[0]['forcesOnSegments'][1]['my'] )
    print('V=',loads[0]['forcesOnSegments'][1]['qz'] )            
    calculated = conn.calculate()
    if calculated == False:
        overloaded(calculated)
        
    # Get the applied loads:
    results = conn.get_results()
    loads = conn.get_loads()
    applied_percentage = results['analysis']['1']['appliedLoadPercentage']   
    if applied_percentage == 1:
        underloaded(applied_percentage)
    
    loads = conn.get_loads()
    loads[0]['forcesOnSegments'][1]['my'] = int(inputs.at[i,'M']*1000)
    loads[0]['forcesOnSegments'][1]['qz'] = a*int(inputs.at[i,'V']*1000)#!!!!
    conn.set_loads(loads)        
    calculated = conn.calculate()
    results = conn.get_results()
    loads = conn.get_loads()
    applied_percentage = results['analysis']['1']['appliedLoadPercentage']  
    applied_M = applied_percentage * loads[0]['forcesOnSegments'][1]['my']
    applied_V = applied_percentage * loads[0]['forcesOnSegments'][1]['qz']

    # Print the results in the output file:
    outputs.at[i, 'proz'] = applied_percentage
    outputs.at[i, 'M_Rd'] = applied_M/1000 # [kNm]
    outputs.at[i, 'V_Rd'] = applied_V/1000 # [kN]

    cost = results['costEstimationResults']['totalEstimatedCost']
    outputs.at[i, 'cost'] = cost
    
    # Every 100 the file is saved
    if i % 100 == 0:
        outputs.to_excel(OutputFileName)


# Add new columns with 0 values
outputs['Offset_Idea'] = ""

outputs["V_contribution"] = abs(( (outputs["V_Rd"]/(outputs["Vpl_y"])) /
                            ( (outputs["V_Rd"]/(outputs["Vpl_y"]))**2 + (outputs["M_Rd"]/(outputs["Mpl_y"]))**2 )**0.5))

outputs["M_contribution"] = abs(( (outputs["M_Rd"]/(outputs["Mpl_y"])) /
                            ( (outputs["V_Rd"]/(outputs["Vpl_y"]))**2 + (outputs["M_Rd"]/(outputs["Mpl_y"]))**2 )**0.5))

outputs["V_norm"] = abs((outputs["V_Rd"]/(outputs["Vpl_y"])))
                    
outputs["M_norm"] = abs(outputs["M_Rd"]/outputs["Mpl_y"])

outputs["target"] = ((outputs["V_Rd"]/(outputs["Vpl_y"]))**2 + (outputs["M_Rd"]/(outputs["Mpl_y"]))**2)**0.5

outputs["Cat_h"] = outputs['h_wid'].apply(lambda x: 0 if x == 0 else 1)

outputs["Cat_t_stiffc"] = outputs['t_stiffc'].apply(lambda x: 0 if x == 0 else 1)

# Rearrange columns
cols = outputs.columns.tolist()
index_2 = cols.index('M')
cols.insert(index_2, cols.pop(cols.index('Offset_Idea')))
# index_2 = cols.index('h_wid')
outputs = outputs[cols]
outputs = outputs[[c for c in outputs.columns if c != 'cost'] + ['cost']]


outputs.to_excel(OutputFileName)

print("Outputfile is produced")





# myexcel = r'T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\04-Data_Generation\02-Output\Knee_perpendicular_n.stiff_Input_full_Q4_xlsx'
# df_3 = open_df_knee_joint_parq(myparquet)#, usecols="A:AS")

# excel_path = myparquet.replace('.parquet', '.xlsx')  # Replace extension
# df_3.to_excel(excel_path, index=False)

# mycsv = r'T:/02_Forschung und Entwicklung/202310_Madesco_IDEA-EUREKA/02_Simulation/GenerationOutput/Knee_widener_I_Output_red_Q4_testfile.csv'
# df_test = pd.read_csv(mycsv)
















