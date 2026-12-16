import runpy
import time
import traceback

import torch

import training as train

# Each entry changes some settings relative to the baseline below; everything else stays at baseline.
BASELINE = {"TRAIN_FRACTION": 0.15, "EPOCHS": 10, "LR": 1e-3, "BATCH_SIZE": 32,
            "CNN_LAYERS": 2, "GRU_LAYERS": 4, "GRU_HIDDEN": 320, "DROPOUT": 0.2}

EXPERIMENTS = [
    #{},                      # baseline
    #{"LR": 5e-4},
    #{"LR": 2e-3},
    #{"CNN_LAYERS": 1},
    #{"CNN_LAYERS": 3},
    #{"CNN_LAYERS": 4},
    #{"GRU_LAYERS": 3},
    #{"GRU_LAYERS": 5},
    #{"GRU_HIDDEN": 256},
    #{"GRU_HIDDEN": 384},
    #{"DROPOUT": 0.1},
    #{"DROPOUT": 0.3},
    #{"GRU_LAYERS": 5, "GRU_HIDDEN": 384},
    #{"GRU_LAYERS": 5, "CNN_LAYERS": 4},
    #{"GRU_LAYERS": 5, "GRU_HIDDEN": 384, "CNN_LAYERS": 4},
    #{"GRU_LAYERS": 6},
    #{"CNN_LAYERS": 4, "GRU_LAYERS": 6, "GRU_HIDDEN": 384},
    #{"CNN_LAYERS": 4, "GRU_LAYERS": 7, "GRU_HIDDEN": 384},
    #{"CNN_LAYERS": 4, "GRU_LAYERS": 6, "GRU_HIDDEN": 448},
    #{"CNN_LAYERS": 4, "GRU_LAYERS": 6, "GRU_HIDDEN": 384, "DROPOUT": 0.3},
    {"CNN_LAYERS": 4, "GRU_LAYERS": 6, "GRU_HIDDEN": 384, "DROPOUT": 0.0},
    {"CNN_LAYERS": 4, "GRU_LAYERS": 6, "GRU_HIDDEN": 384, "DROPOUT": 0.1},
]


def main():
    failed = []
    for n, changes in enumerate(EXPERIMENTS, 1):
        settings = {**BASELINE, **changes}
        for name, value in settings.items():
            setattr(train, name, value)
        label = ", ".join(f"{k}={v}" for k, v in changes.items()) or "baseline"
        print(f"\n######## run {n}/{len(EXPERIMENTS)}: {label} ########")
        t0 = time.time()
        try:
            train.main()   # a finished run is skipped; an interrupted one resumes
        except Exception:
            traceback.print_exc()
            failed.append(label)
            print(f"run '{label}' failed, moving on to the next one")
        finally:
            torch.cuda.empty_cache()
        print(f"run {n} took {(time.time() - t0) / 60:.1f} min")

    print("\n######## all runs finished ########")
    if failed:
        print("failed runs:", failed)
    runpy.run_path("compare_runs.py")


if __name__ == "__main__":
    main()