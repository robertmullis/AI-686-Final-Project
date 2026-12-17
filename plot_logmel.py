import sys

import matplotlib
matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FEAT_DIR = "features"
HOP_SECONDS = 0.01  # 10 ms hop -> 100 frames per second

# usage: python plot_logmel.py [split] [clip index]   e.g.  python plot_logmel.py test 0
split = sys.argv[1] if len(sys.argv) > 1 else "test"
i = int(sys.argv[2]) if len(sys.argv) > 2 else 0

d = f"{FEAT_DIR}/{split}"
offsets = np.load(f"{d}/offsets.npy")
feats = np.load(f"{d}/features.npy", mmap_mode="r")
meta = pd.read_csv(f"{d}/meta.csv", keep_default_na=False)
stats = np.load(f"{FEAT_DIR}/norm_stats.npz")

log_mel = feats[offsets[i]:offsets[i + 1]].astype(np.float32)   # (frames, 80), in dB
normalized = (log_mel - stats["mean"]) / stats["std"]            # what the CNN actually receives
seconds = len(log_mel) * HOP_SECONDS
row = meta.iloc[i]

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, data, title, label in [
    (axes[0], log_mel, "Log-mel spectrogram", "dB"),
    (axes[1], normalized, "Normalized log-mel (CNN input)", "std. units"),
]:
    im = ax.imshow(data.T, origin="lower", aspect="auto", cmap="magma",
                   extent=[0, seconds, 0, data.shape[1]])
    ax.set_ylabel("mel band")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=label)
axes[1].set_xlabel("time (s)")
fig.suptitle(f'{row["accent"]}: "{row["text"]}"', fontsize=10)
fig.tight_layout()

out = f"logmel_{split}_{i}.png"
fig.savefig(out, dpi=150)
print("saved", out)