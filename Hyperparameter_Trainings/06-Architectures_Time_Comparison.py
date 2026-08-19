# Architectures_Time_Comparison.py
import os, re, glob, math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

# --- 1) Point these to your CSV files ---
CSV_FILES = [
    r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\02-Results\03-Time_Simulation\54-27-18-1-Target.csv",
    r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\02-Results\03-Time_Simulation\54-54-27-18-1-Target.csv",
    r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\02-Results\03-Time_Simulation\128-64-32-16-8-1-Target.csv",
    r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\01-Preliminary_Simulations\02-Results\03-Time_Simulation\128-128-64-32-16-8-1-Target.csv",
]


OUT_DIR = r"T:\02_Forschung und Entwicklung\202310_Madesco_IDEA-EUREKA\03_Simulation\02-Final_Code_Version\Outputs" 
os.makedirs(OUT_DIR, exist_ok=True)
SAVE_PATH = os.path.join(OUT_DIR, "R2_vs_Time_Architectures.svg")

# Column candidates (your CSVs may vary; we pick the first that exists)
TIME_CANDIDATES = ["ElapsedTime_s", "elapsed_time_s", "ElapsedTime"]
R2_CANDIDATES   = ["TrainR2", "train_r2", "Train_R2", "trainR2"]
EPOCH_CANDS     = ["epoch", "Epoch", "epochs", "Epochs", "Epoch_Number"]

# Known stop-epochs (optional, used if the CSV doesn't have an epoch column)
KNOWN_EPOCHS = {
    "54 27 18 1": None,             
}

# Plot look
FIGSIZE = (12, 7)
X_LIMIT_SECONDS = 3500              
# ----------------------------

INFTY = r'$\infty$'

def pick_first_column(df, cands):
    for c in cands:
        if c in df.columns:
            return c
    return None

def clean_numeric_series(series):

    return pd.to_numeric(series.astype(str).str.replace(",", "."), errors="coerce")

def clean_label_from_filename(path):
    name = os.path.splitext(os.path.basename(path))[0]
    # remove common prefixes/suffixes
    name = re.sub(r"^R2[_-]?curve[_-]?", "", name, flags=re.IGNORECASE)
    name = re.sub(r"[_-]?Best[_-]?Model$", "", name, flags=re.IGNORECASE)
    # kill the word "Target"
    name = re.sub(r"(?i)\btarget\b", "", name)
    # spaces and trims
    name = name.replace("_", " ").replace("-", " ")
    name = re.sub(r"\s+", " ", name).strip()
    return name

def format_min_sec(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(round(seconds % 60))
    if s == 60:        
        m += 1
        s = 0
    return f"{m} min {s:02d} s"


fig, ax = plt.subplots(figsize=FIGSIZE)
endpoints = []

for csv_path in CSV_FILES:
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        # try semicolon as fallback
        df = pd.read_csv(csv_path, sep=";")
    if df.empty:
        continue

    time_col = pick_first_column(df, TIME_CANDIDATES)
    r2_col   = pick_first_column(df, R2_CANDIDATES)
    if time_col is None or r2_col is None:
        continue

    # clean data
    data = df[[time_col, r2_col]].copy()
    data[time_col] = clean_numeric_series(data[time_col])
    data[r2_col]   = clean_numeric_series(data[r2_col])
    data = data.dropna().sort_values(time_col)
    data = data[data[time_col] >= 0]
    if data.empty:
        continue

    # label (without "Target")
    label = clean_label_from_filename(csv_path)

    # stopping epoch (from column if present, else from mapping)
    epoch_col = pick_first_column(df, EPOCH_CANDS)
    end_epoch = None
    if epoch_col and epoch_col in df.columns:
        try:
            ep_series = pd.to_numeric(df[epoch_col], errors="coerce").dropna().astype(int)
            if not ep_series.empty:
                end_epoch = int(ep_series.iloc[-1])
        except Exception:
            pass
    if end_epoch is None:
        end_epoch = KNOWN_EPOCHS.get(label)

    # pretty epoch text (∞ for the "54 27 18 1" architecture)
    ep_text = INFTY if label == "54 27 18 1" else (str(end_epoch) if end_epoch is not None else None)
    display_label = f"{label} — {ep_text} Epochs" if ep_text else label

    # plot
    x = data[time_col].to_numpy()     # seconds
    y = data[r2_col].to_numpy()
    (line,) = ax.plot(x, y, label=display_label, linewidth=2)

    # end point & vertical line
    end_x = x[-1]
    end_y = y[-1]
    ax.plot([end_x], [end_y], marker="o", ms=6, color=line.get_color())
    ax.axvline(end_x, linestyle=":", color=line.get_color(), linewidth=1.5)

    endpoints.append({
        "x": end_x, "y": end_y,
        "label": label,
        "epoch_text": ep_text,
        "color": line.get_color(),
    })

# ----- Axes: show minutes on x-axis while keeping seconds internally -----
ax.set_xlim(0, X_LIMIT_SECONDS)

# Ticks every 5 minutes (300 s); format ticks as minutes
ax.xaxis.set_major_locator(MultipleLocator(5 * 60))
ax.xaxis.set_major_formatter(FuncFormatter(lambda s, pos: f"{s/60:.0f}"))

ax.set_xlabel("Time [min]", fontsize = 26)
ax.set_ylabel("Train R² Score", fontsize = 26)

# Titles
# plt.title("Train R² Score vs Time [s] \nFixed R² Score = 0.9975")

# Grid & legend
ax.grid(True, linestyle="--", linewidth=1, alpha=1, zorder=0)
LEGEND_LOC = "lower right"   
LEGEND_ANCHOR = (0.98, 0.15) 

leg = ax.legend(
    title="Architecture /w Epochs",
    loc=LEGEND_LOC,
    bbox_to_anchor=LEGEND_ANCHOR,
    framealpha=0.9,
    fontsize=14,
    borderaxespad=0.0,  # padding between legend and axes
)
if leg and leg.get_title():
    leg.get_title().set_fontsize(16)

# ----- Annotations at the bottom: show min+sec for each endpoint -----
ymin, ymax = ax.get_ylim()
for i, ep in enumerate(endpoints):

    y_off = 6 + 8 * (i % 2)
    ax.annotate(format_min_sec(ep["x"]), xy=(ep["x"], ymin), xytext=(0, y_off), textcoords="offset points", ha="center", va="bottom",
        fontsize=14, color=ep["color"], bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))
    
    # # (optional) also show epoch text near the dot if available
    # if ep["epoch_text"]:
    #     ax.annotate(
    #         f"{ep['epoch_text']} Epochs",
    #         xy=(ep["x"], ep["y"]), xytext=(6, 6),  textcoords="offset points", ha="left", va="bottom",
    #         fontsize=9, color=ep["color"], bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6))

plt.tick_params(axis="both", which="major", labelsize=20)
plt.tight_layout()
plt.savefig(SAVE_PATH, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved: {os.path.abspath(SAVE_PATH)}")


