# import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path



def open_df_knee_joint(myxlsx):

    # myxlsx = r'T:/02_Forschung und Entwicklung/202310_Madesco_IDEA-EUREKA/02_Simulation/OutputData/Knee_parallel_I_Output_red_full.xlsx'
    
    df = pd.read_excel(myxlsx, usecols="A:AS")
    
    # open_myxlsx = open_myxlsx.dropna()
    
    # df_costs = open_myxlsx.iloc[:, 98]
    # df_features = open_myxlsx.iloc[:, 0:38]
    
    df["V_contribution"] = abs(( (df["V_Rd"]/(df["Vpl_y"])) /
                               ( (df["V_Rd"]/(df["Vpl_y"]))**2 + (df["M_Rd"]/(df["Mpl_y"]))**2 )**0.5))
    
    
    df["M_contribution"] = abs(( (df["M_Rd"]/(df["Mpl_y"])) /
                               ( (df["V_Rd"]/(df["Vpl_y"]))**2 + (df["M_Rd"]/(df["Mpl_y"]))**2 )**0.5))
    
    
    
    df["V_norm"] = abs((df["V_Rd"]/(df["Vpl_y"])))
                       
    df["M_norm"] = abs(df["M_Rd"]/df["Mpl_y"])
    
    df["target"] = ((df["V_Rd"]/(df["Vpl_y"]))**2 + (df["M_Rd"]/(df["Mpl_y"]))**2)**0.5
    
    df["Cat_h"] = df['h_wid'].apply(lambda x: 0 if x == 0 else 1)
    
    df["Cat_t_stiffc"] = df['t_stiffc'].apply(lambda x: 0 if x == 0 else 1)

    return df

def open_df_knee_joint_parq(myparquet):

    # myxlsx = r'T:/02_Forschung und Entwicklung/202310_Madesco_IDEA-EUREKA/02_Simulation/OutputData/Knee_parallel_I_Output_red_full.xlsx'
    
    df = pd.read_parquet(myparquet)
    
    # open_myxlsx = open_myxlsx.dropna()
    
    # df_costs = open_myxlsx.iloc[:, 98]
    # df_features = open_myxlsx.iloc[:, 0:38]
    
    df["V_contribution"] = abs(( (df["V_Rd"]/(df["Vpl_y"])) /
                               ( (df["V_Rd"]/(df["Vpl_y"]))**2 + (df["M_Rd"]/(df["Mpl_y"]))**2 )**0.5))
    df["M_contribution"] = abs(( (df["M_Rd"]/(df["Mpl_y"])) /
                               ( (df["V_Rd"]/(df["Vpl_y"]))**2 + (df["M_Rd"]/(df["Mpl_y"]))**2 )**0.5))
    df["V_norm"] = abs((df["V_Rd"]/(df["Vpl_y"])))
                       
    df["M_norm"] = abs(df["M_Rd"]/df["Mpl_y"])
    
    df["target"] = ((df["V_Rd"]/(df["Vpl_y"]))**2 + (df["M_Rd"]/(df["Mpl_y"]))**2)**0.5
    
    df["Cat_h"] = df['h_wid'].apply(lambda x: 0 if x == 0 else 1)
    
    df["Cat_t_stiffc"] = df['t_stiffc'].apply(lambda x: 0 if x == 0 else 1)

    return df

def open_df_evaluate(myxlsx):
    open_myxlsx = pd.read_excel(myxlsx, usecols="A:CU")
    open_myxlsx = open_myxlsx.dropna()
    return open_myxlsx


def drop_zero_rows(df, column_name, droprange):
    """
    Drops specific amount of rows where the specified column contains zero values.

    Parameters:
    df (pd.DataFrame): The DataFrame from which to remove rows.
    column_name (str): The name of the column to check for zero values.

    Returns:
    pd.DataFrame: A DataFrame with 50% of the rows where column_name is 0 removed.
    """
    # Filter rows where the column value is zero
    zero_rows = df[df[column_name] == 0]
    
    # Randomly select 50% of these rows
    rows_to_delete = zero_rows.sample(frac=droprange, random_state=42)
    
    # Drop the selected rows from the original DataFrame
    df_cleaned = df.drop(rows_to_delete.index)
    
    return df_cleaned




# =============================================================================
myxlsx = Path(r'T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\03-Data_Generation\03-Output\Knee_widener_I_Input_HEB100_full_Q1.xlsx')
df_1 = open_df_knee_joint(myxlsx)

# myxlsx = r'T:/02_Forschung und Entwicklung/202310_Madesco_IDEA-EUREKA/02_Simulation/OutputData/Knee joint I/QI/Knee_perpendicular_n.stiff_Off0_Output_red_Q1.xlsx'
# df_1_1 = open_df_knee_joint(myxlsx)

# myxlsx = r'T:/02_Forschung und Entwicklung/202310_Madesco_IDEA-EUREKA/02_Simulation/OutputData/Knee joint I/QI/Knee_parallel_I_Output_Q1.xlsx'
# df_2 = open_df_knee_joint(myxlsx)

# myxlsx = r'T:/02_Forschung und Entwicklung/202310_Madesco_IDEA-EUREKA/02_Simulation/OutputData/Knee joint I/QI/Knee_parallel_I_Off0_Output_red_Q1.xlsx'
# df_2_1 = open_df_knee_joint(myxlsx)


# myparquet = r'T:/02_Forschung und Entwicklung/202310_Madesco_IDEA-EUREKA/02_Simulation/OutputData/Knee joint I/QI/Knee_widener_I_Output_red_Q1.parquet'
# df_3 = open_df_knee_joint_parq(myparquet)#, usecols="A:AS")
# df_3 = df_3.dropna()

# myxlsx = r'T:/02_Forschung und Entwicklung/202310_Madesco_IDEA-EUREKA/02_Simulation/OutputData/Knee joint I/QI/Knee_widener_I_Output_red_Q1.xlsx'
# df_3 = open_df_knee_joint(myxlsx)
# df_3 = df_3.dropna()

# myxlsx = r'T:/02_Forschung und Entwicklung/202310_Madesco_IDEA-EUREKA/02_Simulation/OutputData/Knee joint I/QI/Knee_widener_I_Output_Off0_red_Q1.xlsx'
# df_4 = open_df_knee_joint(myxlsx).dropna()
# df_4 = df_4.dropna()


# df = pd.concat([df_1, df_1_1, df_2, df_2_1, df_3], ignore_index=True, axis=0)
df = pd.concat([df_1], ignore_index=True, axis=0)

print(df_1.info())
df_describe = df_1.describe()
# print(df.describe())
# df_1.hist(bins=50, figsize=(15,15))
# plt.show()




# df_2.hist(bins=50, figsize=(15,15))
# plt.show()
# df_2_1.hist(bins=50, figsize=(15,15))
# plt.show()

# df_3.hist(bins=50, figsize=(15,15))
# plt.show()

# df_4.hist(bins=50, figsize=(15,15))
# plt.show()

df = df.drop_duplicates()

# df.to_csv('Knee_Connection_Output_red.csv', index=False)




# df.to_excel('Knee_Connection_Output_red.xlsx', index=False)












    

