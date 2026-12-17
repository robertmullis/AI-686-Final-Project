import numpy as np
import pandas as pd

train_words = set(" ".join(pd.read_csv("features/train/meta.csv", keep_default_na=False)["text"]).split())
test = pd.read_csv("features/test/meta.csv", keep_default_na=False)
test["words"] = test["text"].str.split()
for accent, g in test.groupby("accent"):
    words = [w for ws in g["words"] for w in ws]
    oov = sum(w not in train_words for w in words)
    print(f"{accent:12s} unseen words: {100 * oov / len(words):.1f}%")

meta = pd.read_csv("features/test/meta.csv", keep_default_na=False)
seconds = np.diff(np.load("features/test/offsets.npy")) / 100
meta["rate"] = meta["text"].str.split().str.len() / seconds
print(meta.groupby("accent")["rate"].mean().round(2).sort_values())