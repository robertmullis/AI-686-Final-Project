import sys

import jiwer
import numpy as np
import pandas as pd
import torch

import training as train   # model settings at the top of training.py must match the checkpoint


def scores(df):
    w = jiwer.process_words(df["text"].tolist(), df["prediction"].tolist())
    n_words = w.hits + w.substitutions + w.deletions
    return {"clips": len(df), "words": n_words,
            "WER_%": round(100 * w.wer, 2),
            "CER_%": round(100 * jiwer.cer(df["text"].tolist(), df["prediction"].tolist()), 2),
            "sub_%": round(100 * w.substitutions / n_words, 2),
            "del_%": round(100 * w.deletions / n_words, 2),
            "ins_%": round(100 * w.insertions / n_words, 2)}


def main():
    # usage: python test.py <run folder>     e.g.  python test.py runs/frac1.0_ep30_lr0.0005_...
    run_dir = sys.argv[1].rstrip("/\\")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = train.CNNBiGRU().to(device)
    model.load_state_dict(torch.load(f"{run_dir}/best.pt", map_location=device))
    model.eval()

    test_ds = train.ASRDataset("test")
    loader = train.make_loader(test_ds, np.arange(len(test_ds)), shuffle=False)
    meta = pd.read_csv(f"{train.FEAT_DIR}/test/meta.csv", keep_default_na=False)

    preds = {}
    with torch.no_grad():
        for x, x_lens, _, _, idx in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits, out_lens = model(x.to(device, non_blocking=True), x_lens)
            for i, text in zip(idx.tolist(), train.greedy_decode(logits.float(), out_lens)):
                preds[i] = text

    meta["prediction"] = [preds[i] for i in range(len(meta))]

    per_accent = pd.DataFrame({a: scores(g) for a, g in meta.groupby("accent")}).T
    per_accent = per_accent.astype({"clips": int, "words": int}).sort_values("WER_%")
    overall = scores(meta)

    pd.set_option("display.width", 200)
    print(f"\nTest set: {overall['clips']} clips, {overall['words']} words  (model: {run_dir}/best.pt)")
    print(f"Overall WER: {overall['WER_%']:.2f}%   CER: {overall['CER_%']:.2f}%   "
          f"(substitutions {overall['sub_%']:.2f}%, deletions {overall['del_%']:.2f}%, insertions {overall['ins_%']:.2f}%)")
    print(f"Average of per-accent WERs: {per_accent['WER_%'].astype(float).mean():.2f}%   "
          f"CER: {per_accent['CER_%'].astype(float).mean():.2f}%")
    print("\nPer accent (sorted by WER):")
    print(per_accent.to_string())

    print("\nExamples (2 per accent):")
    for accent, g in meta.groupby("accent"):
        for _, row in g.sample(2, random_state=0).iterrows():
            print(f"[{accent}]\n   REF: {row['text']}\n   HYP: {row['prediction']}")

    meta[["id", "accent", "text", "prediction"]].to_csv(f"{run_dir}/test_predictions.csv", index=False)
    per_accent.to_csv(f"{run_dir}/test_per_accent.csv")
    print(f"\nSaved {run_dir}/test_predictions.csv and {run_dir}/test_per_accent.csv")


if __name__ == "__main__":
    main()