import glob
import json
import os

import pandas as pd

RUNS_DIR = "runs"

rows = []
for run_dir in sorted(glob.glob(f"{RUNS_DIR}/*/")):
    config_path, log_path = f"{run_dir}config.json", f"{run_dir}log.csv"
    if not (os.path.exists(config_path) and os.path.exists(log_path)):
        continue
    with open(config_path) as f:
        config = json.load(f)
    log = pd.read_csv(log_path)
    if log.empty:
        continue
    best = log.loc[log["valid_wer"].idxmin()]
    rows.append({
        "run": os.path.basename(os.path.normpath(run_dir)),
        "frac": config["TRAIN_FRACTION"], "LR": config["LR"], "cnn": config.get("CNN_LAYERS", 2), "gru": config["GRU_LAYERS"],
        "hidden": config["GRU_HIDDEN"], "dropout": config["DROPOUT"], "params_M": config["parameters_M"],
        "epochs_done": f"{int(log['epoch'].max())}/{config['EPOCHS']}",
        "best_valid_WER": best["valid_wer"], "best_epoch": int(best["epoch"]),
        "last_valid_WER": log["valid_wer"].iloc[-1],
        "min_per_epoch": round(log["minutes"].mean(), 1),
    })

if not rows:
    print(f"No finished epochs found in {RUNS_DIR}/")
else:
    table = pd.DataFrame(rows).sort_values("best_valid_WER")
    pd.set_option("display.width", 200)
    print(table.drop(columns="run").to_string(index=False))
    table.to_csv(f"{RUNS_DIR}/summary.csv", index=False)
    print(f"\nBest run: {table.iloc[0]['run']}  ({table.iloc[0]['best_valid_WER']:.2f}% valid WER)")
    print(f"Saved to {RUNS_DIR}/summary.csv")