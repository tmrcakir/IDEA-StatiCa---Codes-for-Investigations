import pandas as pd

infile  = r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\04-Active_Learning\00-Data_Generation\01-Input\02-Knee_stiffnerc_no_widener\Knee_parallel_I_Input_stiffc.xlsx"
sheet   = 0   # sheet index or sheet name
outfile = r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\04-Active_Learning\00-Data_Generation\01-Input\02-Knee_stiffnerc_no_widener\Knee_parallel_I_Input_stiffc.parquet"

# Read everything as text to preserve exactly what's in the cells
df = pd.read_excel(infile, sheet_name=sheet, dtype=object)

# Convert NaNs to empty strings and strip stray spaces
df = df.map(lambda x: "" if pd.isna(x) else str(x).strip())

# Write to Parquet
df.to_parquet(outfile, index=False)