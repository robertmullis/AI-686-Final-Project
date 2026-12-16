import csv
import json
import math
import os
import time

import jiwer
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler

# ---------------- settings ----------------
FEAT_DIR = "features"
RUNS_DIR = "runs"         # every combination of settings gets its own folder in here
TRAIN_FRACTION = 1.0      # final model: all training data (0.15 was used for tuning)
EPOCHS = 30               # final model: 30 epochs (10 was used for tuning)
BATCH_SIZE = 32
LR = 1e-3
NUM_WORKERS = 2
CNN_CHANNELS = 32
CNN_LAYERS = 4            # first 2 layers use stride 2 (time /4); extra layers use stride 1
GRU_HIDDEN = 384
GRU_LAYERS = 6
DROPOUT = 0.2
SEED = 0
LOG_EVERY = 200           # print loss and speed every N batches


def run_name():
    return (f"frac{TRAIN_FRACTION}_ep{EPOCHS}_lr{LR}_bs{BATCH_SIZE}_cnn{CNN_LAYERS}x{CNN_CHANNELS}"
            f"_L{GRU_LAYERS}_H{GRU_HIDDEN}_drop{DROPOUT}_seed{SEED}")

CHARS = " 'abcdefghijklmnopqrstuvwxyz"
INDEX_2_CHAR = {i + 1: c for i, c in enumerate(CHARS)}  # 0 is the CTC blank
NUM_CLASSES = len(CHARS) + 1
N_MELS = 80


# ---------------- data ----------------
class ASRDataset(Dataset):
    def __init__(self, split):
        self.dir = f"{FEAT_DIR}/{split}"
        self.feats = None  # opened lazily inside each worker (memmaps must not be pickled)
        self.offsets = np.load(f"{self.dir}/offsets.npy")
        self.targets = np.load(f"{self.dir}/targets.npy")
        self.t_offsets = np.load(f"{self.dir}/target_offsets.npy")
        self.accents = np.load(f"{self.dir}/accents.npy")
        stats = np.load(f"{FEAT_DIR}/norm_stats.npz")
        self.mean = stats["mean"].astype(np.float32)
        self.std = stats["std"].astype(np.float32)
        self.lengths = np.diff(self.offsets)
        self.texts = pd.read_csv(f"{self.dir}/meta.csv", keep_default_na=False)["text"].tolist()

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, i):
        if self.feats is None:
            self.feats = np.load(f"{self.dir}/features.npy", mmap_mode="r")
        x = self.feats[self.offsets[i]:self.offsets[i + 1]].astype(np.float32)
        x = (x - self.mean) / self.std
        y = self.targets[self.t_offsets[i]:self.t_offsets[i + 1]]
        return torch.from_numpy(x), torch.from_numpy(y), i


def collate(batch):
    xs, ys, idx = zip(*batch)
    x_lens = torch.tensor([len(x) for x in xs])
    y_lens = torch.tensor([len(y) for y in ys])
    x = pad_sequence(xs, batch_first=True)  # pad only to the longest clip in this batch
    y = torch.cat(ys)                        # CTCLoss accepts concatenated targets
    return x, x_lens, y, y_lens, torch.tensor(idx)


class BucketSampler(Sampler):
    """Batches of clips with similar length; batch order shuffled each epoch."""
    def __init__(self, lengths, indices, batch_size, shuffle):
        self.lengths, self.indices = lengths, np.asarray(indices)
        self.batch_size, self.shuffle = batch_size, shuffle

    def __iter__(self):
        lens = self.lengths[self.indices].astype(np.float64)
        if self.shuffle:
            lens = lens + np.random.rand(len(lens)) * 20
        order = self.indices[np.argsort(lens)]
        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            np.random.shuffle(batches)
        return iter([b.tolist() for b in batches])

    def __len__(self):
        return math.ceil(len(self.indices) / self.batch_size)


def subset_by_accent(accents, fraction, seed):
    """Take the same fraction of clips from every accent."""
    if fraction >= 1.0:
        return np.arange(len(accents))
    rng = np.random.default_rng(seed)
    picked = []
    for a in np.unique(accents):
        idx = np.flatnonzero(accents == a)
        picked.append(rng.choice(idx, size=max(1, int(len(idx) * fraction)), replace=False))
    return np.sort(np.concatenate(picked))


def make_loader(dataset, indices, shuffle):
    sampler = BucketSampler(dataset.lengths, indices, BATCH_SIZE, shuffle)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate,
                      num_workers=NUM_WORKERS, pin_memory=True,
                      persistent_workers=NUM_WORKERS > 0)


# ---------------- model ----------------
class CNNBiGRU(nn.Module):
    def __init__(self):
        super().__init__()
        layers, in_ch, freq = [], 1, N_MELS
        for i in range(CNN_LAYERS):
            stride = 2 if i < 2 else 1   # only the first two layers downsample
            layers += [nn.Conv2d(in_ch, CNN_CHANNELS, kernel_size=3, stride=stride, padding=1),
                       nn.BatchNorm2d(CNN_CHANNELS), nn.GELU()]
            in_ch = CNN_CHANNELS
            freq = (freq - 1) // stride + 1
        self.cnn = nn.Sequential(*layers)
        self.proj = nn.Linear(CNN_CHANNELS * freq, GRU_HIDDEN)
        self.gru = nn.GRU(GRU_HIDDEN, GRU_HIDDEN, num_layers=GRU_LAYERS, batch_first=True,
                          bidirectional=True, dropout=DROPOUT)
        self.dropout = nn.Dropout(DROPOUT)
        self.out = nn.Linear(2 * GRU_HIDDEN, NUM_CLASSES)

    @staticmethod
    def output_lengths(x_lens):
        for _ in range(min(CNN_LAYERS, 2)):
            x_lens = (x_lens - 1) // 2 + 1
        return x_lens

    def forward(self, x, x_lens):
        x = self.cnn(x.unsqueeze(1))                 # (B, C, T', F')
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        x = self.dropout(self.proj(x))
        out_lens = self.output_lengths(x_lens)
        packed = pack_padded_sequence(x, out_lens.cpu(), batch_first=True, enforce_sorted=False)
        x, _ = self.gru(packed)
        x, _ = pad_packed_sequence(x, batch_first=True, total_length=t)
        return self.out(self.dropout(x)), out_lens   # logits (B, T', NUM_CLASSES)


# ---------------- decoding and evaluation ----------------
def greedy_decode(logits, out_lens):
    best = logits.argmax(dim=-1).cpu().numpy()
    texts = []
    for seq, n in zip(best, out_lens.tolist()):
        chars, prev = [], 0
        for k in seq[:n]:
            if k != prev and k != 0:
                chars.append(INDEX_2_CHAR[int(k)])
            prev = k
        texts.append(" ".join("".join(chars).split()))
    return texts


@torch.no_grad()
def evaluate(model, loader, dataset, device, ctc):
    model.eval()
    preds, total_loss, n_batches = {}, 0.0, 0
    for x, x_lens, y, y_lens, idx in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits, out_lens = model(x.to(device, non_blocking=True), x_lens)
        log_probs = logits.float().log_softmax(-1).transpose(0, 1)
        total_loss += ctc(log_probs, y.to(device), out_lens, y_lens).item()
        n_batches += 1
        for i, text in zip(idx.tolist(), greedy_decode(logits.float(), out_lens)):
            preds[i] = text
    order = sorted(preds)
    refs = [dataset.texts[i] for i in order]
    hyps = [preds[i] for i in order]
    model.train()
    return jiwer.wer(refs, hyps), jiwer.cer(refs, hyps), total_loss / n_batches, refs, hyps


# ---------------- training ----------------
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training on", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    ckpt_dir = f"{RUNS_DIR}/{run_name()}"
    os.makedirs(ckpt_dir, exist_ok=True)
    print("run folder:", ckpt_dir)

    train_ds, valid_ds = ASRDataset("train"), ASRDataset("valid")
    train_idx = subset_by_accent(train_ds.accents, TRAIN_FRACTION, SEED)
    hours = train_ds.lengths[train_idx].sum() / 100 / 3600
    print(f"train: {len(train_idx)} clips ({hours:.1f} h), valid: {len(valid_ds)} clips")
    train_loader = make_loader(train_ds, train_idx, shuffle=True)
    valid_loader = make_loader(valid_ds, np.arange(len(valid_ds)), shuffle=False)

    model = CNNBiGRU().to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=EPOCHS * len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    config = {"TRAIN_FRACTION": TRAIN_FRACTION, "EPOCHS": EPOCHS, "LR": LR, "BATCH_SIZE": BATCH_SIZE,
              "CNN_CHANNELS": CNN_CHANNELS, "CNN_LAYERS": CNN_LAYERS, "GRU_LAYERS": GRU_LAYERS, "GRU_HIDDEN": GRU_HIDDEN,
              "DROPOUT": DROPOUT, "SEED": SEED, "train_hours": round(float(hours), 1),
              "parameters_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
    with open(f"{ckpt_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)
    log_path = f"{ckpt_dir}/log.csv"

    start_epoch, best_wer = 0, float("inf")
    last_path = f"{ckpt_dir}/last.pt"
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best_wer = ckpt["epoch"] + 1, ckpt["best_wer"]
        print(f"resumed from epoch {start_epoch}, best valid WER so far {best_wer:.4f}")

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        t0, running, epoch_loss, n_steps = time.time(), 0.0, 0.0, 0
        for step, (x, x_lens, y, y_lens, _) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits, out_lens = model(x, x_lens)
            log_probs = logits.float().log_softmax(-1).transpose(0, 1)  # (T, B, C) for CTCLoss
            loss = ctc(log_probs, y, out_lens, y_lens)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item()
            epoch_loss += loss.item()
            n_steps += 1
            if step % LOG_EVERY == 0:
                per_batch = (time.time() - t0) / step
                print(f"epoch {epoch + 1} step {step}/{len(train_loader)} "
                      f"loss {running / LOG_EVERY:.3f} lr {scheduler.get_last_lr()[0]:.2e} "
                      f"{per_batch:.3f}s/batch, epoch ETA {per_batch * (len(train_loader) - step) / 60:.1f} min")
                running = 0.0

        wer, cer, valid_loss, refs, hyps = evaluate(model, valid_loader, valid_ds, device, ctc)
        minutes = (time.time() - t0) / 60
        print(f"== epoch {epoch + 1} done in {minutes:.1f} min, train loss {epoch_loss / n_steps:.3f}, "
              f"valid loss {valid_loss:.3f}, valid WER {wer * 100:.2f}%, valid CER {cer * 100:.2f}%")
        for r, h in list(zip(refs, hyps))[:3]:
            print(f"   REF: {r}\n   HYP: {h}")

        if wer < best_wer:
            best_wer = wer
            torch.save(model.state_dict(), f"{ckpt_dir}/best.pt")
            print(f"   new best model saved ({wer * 100:.2f}%)")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_wer": best_wer}, last_path)

        new_file = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["epoch", "train_loss", "valid_loss", "valid_wer", "valid_cer", "minutes"])
            writer.writerow([epoch + 1, round(epoch_loss / n_steps, 4), round(valid_loss, 4),
                             round(wer * 100, 2), round(cer * 100, 2), round(minutes, 2)])


if __name__ == "__main__":
    main()