
from pathlib import Path
import pandas as pd

csv_path  = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\03-Active_Learning\00-Data_Generation\02_Reduction\Data_Q4\Knee_I_Input_reduced.csv")     # <- your CSV
excel_out = Path(r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\03-Active_Learning\00-Data_Generation\02_Reduction\Data_Q4\Knee_I_Input_reduced.xlsx")   # <- where to save

df = pd.read_csv(csv_path)
df.to_excel(excel_out, index=False)