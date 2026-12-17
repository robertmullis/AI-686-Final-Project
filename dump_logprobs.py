import os
import sys

import numpy as np
import pandas as pd
import torch

import training as train   # model settings at the top of training.py must match the checkpoint

OUT_DIR = "lm"


def dump(model, split, device):
    ds = train.ASRDataset(split)
    loader = train.make_loader(ds, np.arange(len(ds)), shuffle=False)
    per_clip = {}
    with torch.no_grad():
        for x, x_lens, _, _, idx in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits, out_lens = model(x.to(device, non_blocking=True), x_lens)
            log_probs = logits.float().log_softmax(-1).cpu().numpy()
            for row, i, n in zip(log_probs, idx.tolist(), out_lens.tolist()):
                per_clip[i] = row[:n].astype(np.float16)
    clips = [per_clip[i] for i in range(len(ds))]
    offsets = np.cumsum([0] + [len(c) for c in clips])
    np.savez(f"{OUT_DIR}/{split}_logprobs.npz", log_probs=np.concatenate(clips), offsets=offsets)
    pd.read_csv(f"{train.FEAT_DIR}/{split}/meta.csv", keep_default_na=False) \
        .to_csv(f"{OUT_DIR}/{split}_meta.csv", index=False)
    print(f"{split}: {len(clips)} clips, {offsets[-1]} frames -> {OUT_DIR}/{split}_logprobs.npz")


def main():
    # usage: python dump_logprobs.py <run folder>
    run_dir = sys.argv[1].rstrip("/\\")
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = train.CNNBiGRU().to(device)
    model.load_state_dict(torch.load(f"{run_dir}/best.pt", map_location=device))
    model.eval()
    for split in ["valid", "test"]:
        dump(model, split, device)


if __name__ == "__main__":
    main()