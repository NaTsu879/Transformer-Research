import re
import pandas as pd
import matplotlib.pyplot as plt
import os

# -----------------------------
# CONFIG
# -----------------------------
log_file_1 = "gpu_profile_BigBird.log"
log_file_2 = "gpu_profile_BERT.log"
label_1 = "BigBird"
label_2 = "BERT"
output_dir = "plots"
os.makedirs(output_dir, exist_ok=True)
SMOOTH_WINDOW = 50

# -----------------------------
# PARSE FILE
# -----------------------------
pattern = re.compile(
    r"\[(.+?)\]\s+Time:\s+([\d.]+) ms \| VRAM_d:\s+([\d.]+) MB \| Total:\s+([\d.]+) MB \| Peak:\s+([\d.]+) MB"
)

def parse_log(log_file):
    data = {"Block": [], "Time_ms": [], "VRAM_MB": [], "Total_MB": [], "Peak_MB": []}
    with open(log_file, "r") as f:
        for line in f:
            match = pattern.match(line.strip())
            if match:
                block, time_ms, vram, total, peak = match.groups()
                data["Block"].append(block.strip())
                data["Time_ms"].append(float(time_ms))
                data["VRAM_MB"].append(float(vram))
                data["Total_MB"].append(float(total))
                data["Peak_MB"].append(float(peak))
    return pd.DataFrame(data)

df1 = parse_log(log_file_1)
df2 = parse_log(log_file_2)

# -----------------------------
# AUTO-DETECT BLOCKS
# -----------------------------
blocks_1 = set(df1["Block"].unique())
blocks_2 = set(df2["Block"].unique())

print(f"Blocks in {label_1}: {blocks_1}")
print(f"Blocks in {label_2}: {blocks_2}")

# Shared blocks (same name in both files)
shared_blocks = blocks_1 & blocks_2

# Attention block keywords — used to auto-pair differently named attention blocks
ATTENTION_KEYWORDS = ["attention", "attn"]

def is_attention_block(name):
    return any(kw in name.lower() for kw in ATTENTION_KEYWORDS)

# Find attention blocks unique to each file
attn_only_1 = [b for b in blocks_1 - blocks_2 if is_attention_block(b)]
attn_only_2 = [b for b in blocks_2 - blocks_1 if is_attention_block(b)]

# Pair them up
attention_pairs = list(zip(attn_only_1, attn_only_2))

print(f"\nShared blocks: {shared_blocks}")
print(f"Attention pairs (cross-model): {attention_pairs}")

# -----------------------------
# PLOTTING FUNCTION
# -----------------------------
def plot_comparison(df1, df2, block_name_1, block_name_2,
                    label1="Run 1", label2="Run 2",
                    smooth_window=50, plot_title=None):
    b1 = df1[df1["Block"] == block_name_1].reset_index(drop=True)
    b2 = df2[df2["Block"] == block_name_2].reset_index(drop=True)

    if b1.empty:
        print(f"Warning: No data found for block '{block_name_1}' in {label1}. Skipping.")
        return
    if b2.empty:
        print(f"Warning: No data found for block '{block_name_2}' in {label2}. Skipping.")
        return

    vram1 = b1["VRAM_MB"].rolling(window=smooth_window, min_periods=1).mean()
    time1 = b1["Time_ms"].rolling(window=smooth_window, min_periods=1).mean()
    total1 = b1["Total_MB"].rolling(window=smooth_window, min_periods=1).mean()
    peak1 = b1["Peak_MB"].rolling(window=smooth_window, min_periods=1).mean()
    
    vram2 = b2["VRAM_MB"].rolling(window=smooth_window, min_periods=1).mean()
    time2 = b2["Time_ms"].rolling(window=smooth_window, min_periods=1).mean()
    total2 = b2["Total_MB"].rolling(window=smooth_window, min_periods=1).mean()
    peak2 = b2["Peak_MB"].rolling(window=smooth_window, min_periods=1).mean()

    title = plot_title or f"{block_name_1} vs {block_name_2}"

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(title, fontsize=16, fontweight="bold")

    # VRAM
    axes[0, 0].plot(b1.index, vram1, color="blue", alpha=0.85, label=f"{label1} ({block_name_1})")
    axes[0, 0].plot(b2.index, vram2, color="red",  alpha=0.85, label=f"{label2} ({block_name_2})")
    axes[0, 0].set_title("VRAM Usage (Smoothed)")
    axes[0, 0].set_xlabel("Index / Count")
    axes[0, 0].set_ylabel("VRAM (MB)")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Time
    axes[0, 1].plot(b1.index, time1, color="orange", alpha=0.85, label=f"{label1} ({block_name_1})")
    axes[0, 1].plot(b2.index, time2, color="green",  alpha=0.85, label=f"{label2} ({block_name_2})")
    axes[0, 1].set_title("Time (Smoothed)")
    axes[0, 1].set_xlabel("Index / Count")
    axes[0, 1].set_ylabel("Time (ms)")
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Total Memory
    axes[1, 0].plot(b1.index, total1, color="purple", alpha=0.85, label=f"{label1} ({block_name_1})")
    axes[1, 0].plot(b2.index, total2, color="cyan",  alpha=0.85, label=f"{label2} ({block_name_2})")
    axes[1, 0].set_title("Total Memory (Smoothed)")
    axes[1, 0].set_xlabel("Index / Count")
    axes[1, 0].set_ylabel("Total Memory (MB)")
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Peak Memory
    axes[1, 1].plot(b1.index, peak1, color="brown", alpha=0.85, label=f"{label1} ({block_name_1})")
    axes[1, 1].plot(b2.index, peak2, color="magenta",  alpha=0.85, label=f"{label2} ({block_name_2})")
    axes[1, 1].set_title("Peak Memory (Smoothed)")
    axes[1, 1].set_xlabel("Index / Count")
    axes[1, 1].set_ylabel("Peak Memory (MB)")
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()

    safe_title = title.replace(" ", "_").replace("/", "-")
    save_path = os.path.join(output_dir, f"{safe_title}_comparison.png")
    plt.savefig(save_path, dpi=150)
    print(f"Saved plot: {save_path}")
    plt.show()

# -----------------------------
# PLOT SHARED BLOCKS
# -----------------------------
for block in shared_blocks:
    plot_comparison(df1, df2, block, block,
                    label1=label_1, label2=label_2,
                    smooth_window=SMOOTH_WINDOW,
                    plot_title=f"{block} — {label_1} vs {label_2}")

# -----------------------------
# PLOT ATTENTION PAIRS (cross-model)
# -----------------------------
for b1_name, b2_name in attention_pairs:
    plot_comparison(df1, df2, b1_name, b2_name,
                    label1=label_1, label2=label_2,
                    smooth_window=SMOOTH_WINDOW,
                    plot_title=f"Attention Comparison — {label_1} vs {label_2}")