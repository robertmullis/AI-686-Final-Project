"""Accented English speech recognition: CNN + BiGRU + CTC trained from scratch on AESRC2020 (pengyizhou/accented_english).

What this script does:
  1. Prepare the data: load the parquet files, clean up the transcripts, remove validation/test
     sentences that also appear in training, compute log-mel features (skipped if features already
     exist). Saves an image of one example CNN input.

  2. Train the model and plot the training loss. 
     What happens next is determined by the 'TEST' switch:
       TEST = False: check the model on the validation set after every epoch, plot validation
                     loss and WER, and keep the epoch with the best validation WER.
       TEST = True:  train for the full number of epochs without validation, then check the
                     final model once on the test set.
  3. Report the results: overall WER and CER, average of the per-accent WERs, per-accent results (error types, speaking
     rate, unseen words), example transcriptions, plots and CSV files.

Run from the project folder:  python fpcode.py

To evaluate the model you already trained instead, set:
TEST = True
REUSE_CHECKPOINT = "runs/frac1.0_ep30_lr0.0005_bs32_cnn4x32_L6_H384_drop0.2_seed0/best.pt"
"""

import csv
import io
import json
import math
import os
import re
import time

import jiwer
import librosa
import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from datasets import Audio, load_dataset
from matplotlib.ticker import MaxNLocator
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler

# =============================== settings ===============================
TEST = False                 # False: train + validate. True: train + test (use only for the final evaluation).
REUSE_CHECKPOINT = None      # path to a trained model (.pt) to skip training, e.g.
                             # "runs/frac1.0_ep30_lr0.0005_bs32_cnn4x32_L6_H384_drop0.2_seed0/best.pt"

PARQUET_DIR = "accented_english/data"   # train-*, valid-*, test-* parquet files
FEAT_DIR = "features"                   # log-mel features (created once, reused afterwards)
RUNS_DIR = "runs"
EXAMPLE_CLIP = 0                        # training clip shown in the log-mel example plot

# data preparation
MIN_SEC, MAX_SEC = 1.0, 16.0            # duration filter, training split only
NUM_PROC = 4                            # processes for loading the parquet files
SAMPLE_RATE, N_FFT, WIN_LENGTH, HOP_LENGTH, N_MELS = 16_000, 512, 400, 160, 80

# model and training (final settings chosen by tuning on the validation set)
TRAIN_FRACTION = 1.0
EPOCHS = 30
BATCH_SIZE = 32
LR = 5e-4
GRAD_CLIP = 1.0
CNN_CHANNELS = 32
CNN_LAYERS = 4                          # first 2 layers stride 2 (time /4), extra layers stride 1
GRU_HIDDEN = 384
GRU_LAYERS = 6
DROPOUT = 0.2
SEED = 0
NUM_WORKERS = 2
LOG_EVERY = 200
WEIGHT_DECAY = 1e-2
BUCKET_JITTER = 20

ACCENTS = ['AMERICAN', 'BRITISH', 'CHINESE', 'INDIAN', 'JAPANESE', 'KOREAN', 'PORTUGUESE', 'RUSSIAN']
CHARS = " 'abcdefghijklmnopqrstuvwxyz"
ACCENT_2_INDEX = {a: i for i, a in enumerate(ACCENTS)}
CHAR_2_INDEX = {c: i + 1 for i, c in enumerate(CHARS)}    # index 0 is the CTC blank
INDEX_2_CHAR = {i: c for c, i in CHAR_2_INDEX.items()}
NUM_CLASSES = len(CHARS) + 1


# =============================== 1. data ===============================
def normalize(text):
    text = re.sub(r"[^a-z' ]", " ", text.lower())
    return " ".join(text.split())


def add_duration(batch):
    batch["duration"] = [sf.info(io.BytesIO(a["bytes"])).duration for a in batch["audio"]]
    return batch


def add_text(batch):
    batch["text"] = [normalize(t) for t in batch["transcription"]]
    return batch


def load_splits():
    """Load the parquet files, add duration and normalized text, remove valid/test sentences seen in train."""
    
    splits = {}
    for split in ["train", "valid", "test"]:
        ds = load_dataset("parquet", data_files=f"{PARQUET_DIR}/{split}*.parquet", split="train")
        ds = ds.cast_column("audio", Audio(decode=False))
        ds = ds.map(add_duration, batched=True, num_proc=NUM_PROC)
        ds = ds.map(add_text, batched=True, num_proc=NUM_PROC)
        splits[split] = ds
        print(f"{split}: {len(ds)} clips, {sum(ds['duration']) / 3600:.1f} h")

    train_texts = set(splits["train"]["text"])
    for split in ["valid", "test"]:
        before = len(splits[split])
        splits[split] = splits[split].filter(lambda t: t != "" and t not in train_texts, input_columns="text")
        print(f"{split}: removed {before - len(splits[split])} clips whose sentence occurs in train")
    before = len(splits["train"])

    splits["train"] = splits["train"].filter(
        lambda d, t: MIN_SEC <= d <= MAX_SEC and t != "", input_columns=["duration", "text"])
    print(f"train: kept {len(splits['train'])} of {before} clips ({MIN_SEC}-{MAX_SEC} s)")

    return splits


def load_audio(audio_bytes):
    y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    return y


def log_mel(y):
    mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT, win_length=WIN_LENGTH,
                                         hop_length=HOP_LENGTH, n_mels=N_MELS)
    return librosa.power_to_db(mel).T.astype(np.float16)


def preprocess_split(ds, split):
    """Write unpadded log-mel features (clip i = features[offsets[i]:offsets[i+1]]), targets and metadata."""
    
    out = f"{FEAT_DIR}/{split}"
    os.makedirs(out, exist_ok=True)
    num_clips = len(ds)
    # +2 frames per clip as a safety margin for rounding in the frame count
    capacity = sum(round(d * SAMPLE_RATE) // HOP_LENGTH + 1 for d in ds["duration"]) + 2 * num_clips
    feats = np.lib.format.open_memmap(f"{out}/features.npy", mode="w+", dtype=np.float16, shape=(capacity, N_MELS))
    
    offsets = np.zeros(num_clips + 1, dtype=np.int64) # clip i is feats[offsets[i]:offsets[i + 1]]
    accents = np.zeros(num_clips, dtype=np.int64)
    targets = []
    for i, entry in enumerate(ds):
        clip_feats = log_mel(load_audio(entry["audio"]["bytes"]))
        start, end = offsets[i], offsets[i] + len(clip_feats)
        feats[start:end] = clip_feats
        offsets[i + 1] = end
        accents[i] = ACCENT_2_INDEX[entry["accent"]]
        targets.append([CHAR_2_INDEX[c] for c in entry["text"]])
        if i % 5000 == 0:
            print(f"  {split}: {i}/{num_clips}")
    feats.flush()
    
    np.save(f"{out}/offsets.npy", offsets)
    np.save(f"{out}/accents.npy", accents)
    np.save(f"{out}/targets.npy", np.concatenate(targets).astype(np.int64))
    np.save(f"{out}/target_offsets.npy", np.cumsum([0] + [len(t) for t in targets]))
    pd.DataFrame({"id": ds["id"], "accent": ds["accent"], "speaker": ds["speaker"], "text": ds["text"]}) \
        .to_csv(f"{out}/meta.csv", index=False)
    print(f"{split}: {num_clips} clips, {offsets[-1]} frames")
    
    return feats, int(offsets[-1])


def save_norm_stats(feats, total_frames, chunk=1_000_000):
    """Mean and standard deviation of each mel band over all training frames, read in chunks to save memory."""

    band_sum = np.zeros(N_MELS)
    band_sq_sum = np.zeros(N_MELS)
    for start in range(0, total_frames, chunk):
        frames = feats[start:min(start + chunk, total_frames)].astype(np.float64)
        band_sum += frames.sum(0)
        band_sq_sum += (frames ** 2).sum(0)
    mean = band_sum / total_frames
    std = np.sqrt(band_sq_sum / total_frames - mean ** 2)
    np.savez(f"{FEAT_DIR}/norm_stats.npz", mean=mean, std=std)


def prepare_data():
    if all(os.path.exists(f"{FEAT_DIR}/{s}/meta.csv") for s in ["train", "valid", "test"]) \
            and os.path.exists(f"{FEAT_DIR}/norm_stats.npz"):
        print(f"features found in {FEAT_DIR}/, skipping loading and preprocessing")
        return
    splits = load_splits()
    feats, frames = preprocess_split(splits["train"], "train")
    save_norm_stats(feats, frames)
    preprocess_split(splits["valid"], "valid")
    preprocess_split(splits["test"], "test")


def plot_logmel_example(split="train", i=EXAMPLE_CLIP, out_dir="."):
    """Plot one clip's log-mel spectrogram and the normalized version that goes into the CNN."""
    
    split_dir = f"{FEAT_DIR}/{split}"
    offsets = np.load(f"{split_dir}/offsets.npy")
    feats = np.load(f"{split_dir}/features.npy", mmap_mode="r")
    row = pd.read_csv(f"{split_dir}/meta.csv", keep_default_na=False).iloc[i]
    stats = np.load(f"{FEAT_DIR}/norm_stats.npz")
    clip_feats = feats[offsets[i]:offsets[i + 1]].astype(np.float32)
    normalized = (clip_feats - stats["mean"]) / stats["std"]
    seconds = len(clip_feats) * HOP_LENGTH / SAMPLE_RATE

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, data, title, label in [(axes[0], clip_feats, "Log-mel spectrogram", "dB"),
                                   (axes[1], normalized, "Normalized log-mel (CNN input)", "std. units")]:
        im = ax.imshow(data.T, origin="lower", aspect="auto", cmap="magma", extent=[0, seconds, 0, N_MELS])
        ax.set_ylabel("mel band")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label=label)
    axes[1].set_xlabel("time (s)")
    fig.suptitle(f'{row["accent"]}: "{row["text"]}"', fontsize=10)
    fig.tight_layout()
    path = f"{out_dir}/logmel_example.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    
    print(f"\nExample CNN input: {split} clip {i}, {row['accent']}, {seconds:.2f} s, "
          f"{len(clip_feats)} frames x {N_MELS} mel bands -> {len(clip_feats) // 4} output frames after the CNN")
    print(f'   text: "{row["text"]}"')
    print(f"   log-mel range {clip_feats.min():.1f} to {clip_feats.max():.1f} dB; normalized mean {normalized.mean():.2f}, "
          f"std {normalized.std():.2f}")
    print(f"   saved {path}")


class ASRDataset(Dataset):
    def __init__(self, split):
        self.dir = f"{FEAT_DIR}/{split}"
        self.feats = None   # opened lazily in each worker (memmaps must not be pickled)
        self.offsets = np.load(f"{self.dir}/offsets.npy")
        self.targets = np.load(f"{self.dir}/targets.npy")
        self.target_offsets = np.load(f"{self.dir}/target_offsets.npy")
        self.accents = np.load(f"{self.dir}/accents.npy")
        stats = np.load(f"{FEAT_DIR}/norm_stats.npz")
        self.mean, self.std = stats["mean"].astype(np.float32), stats["std"].astype(np.float32)
        self.lengths = np.diff(self.offsets)
        self.meta = pd.read_csv(f"{self.dir}/meta.csv", keep_default_na=False)

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, i):
        if self.feats is None:
            self.feats = np.load(f"{self.dir}/features.npy", mmap_mode="r")
        x = (self.feats[self.offsets[i]:self.offsets[i + 1]].astype(np.float32) - self.mean) / self.std
        y = self.targets[self.target_offsets[i]:self.target_offsets[i + 1]]
        return torch.from_numpy(x), torch.from_numpy(y), i


def collate(batch):
    """Pad a batch's clips to the same length and join their transcripts end to end (needed for CTCLoss)."""
    xs, ys, idx = zip(*batch)
    x_lens = torch.tensor([len(x) for x in xs])
    y_lens = torch.tensor([len(y) for y in ys])
    return (pad_sequence(xs, batch_first=True), x_lens,
            torch.cat(ys), y_lens, torch.tensor(idx))


class BucketSampler(Sampler):
    """Batches of clips with similar length; batch order shuffled every epoch."""
    def __init__(self, lengths, indices, batch_size, shuffle):
        self.lengths, self.indices, self.batch_size, self.shuffle = lengths, np.asarray(indices), batch_size, shuffle

    def __iter__(self):
        lens = self.lengths[self.indices].astype(np.float64)
        if self.shuffle:
            lens = lens + np.random.rand(len(lens)) * BUCKET_JITTER
        order = self.indices[np.argsort(lens)]
        batches = [order[i:i + self.batch_size].tolist() for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            np.random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.indices) / self.batch_size)


def subset_by_accent(accents, fraction, seed):
    """Pick the same fraction of clips from every accent (used for quick tuning runs)."""
    
    if fraction >= 1.0:
        return np.arange(len(accents))
    rng = np.random.default_rng(seed)

    picked = []
    for accent in np.unique(accents):
        accent_clips = np.flatnonzero(accents == accent)
        size = max(1, int(len(accent_clips) * fraction))
        picked.append(rng.choice(accent_clips, size=size, replace=False))
    return np.sort(np.concatenate(picked))


def make_loader(ds, indices, shuffle):
    return DataLoader(ds, batch_sampler=BucketSampler(ds.lengths, indices, BATCH_SIZE, shuffle), collate_fn=collate,
                      num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS > 0)


# =============================== model ===============================
class CNNBiGRU(nn.Module):
    def __init__(self):
        super().__init__()
        layers, in_ch, freq = [], 1, N_MELS
        for i in range(CNN_LAYERS):
            stride = 2 if i < 2 else 1
            layers += [nn.Conv2d(in_ch, CNN_CHANNELS, kernel_size=3, stride=stride, padding=1),
                       nn.BatchNorm2d(CNN_CHANNELS), nn.GELU()]
            in_ch, freq = CNN_CHANNELS, (freq - 1) // stride + 1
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
        x = self.cnn(x.unsqueeze(1)) 
        batch, channels, steps, freq = x.shape
        x = x.permute(0, 2, 1, 3).reshape(batch, steps, channels * freq) # one feature vector per time step
        x = self.dropout(self.proj(x))
        out_lens = self.output_lengths(x_lens)
        packed = pack_padded_sequence(x, out_lens.cpu(), batch_first=True, enforce_sorted=False)
        
        x, _ = self.gru(packed)
        x, _ = pad_packed_sequence(x, batch_first=True, total_length=steps)
        return self.out(self.dropout(x)), out_lens # logits (batch, steps, NUM_CLASSES)


def greedy_decode(logits, out_lens):
    """Most likely character at each step, then merge repeats and drop blanks."""
    texts = []
    for char_ids, length in zip(logits.argmax(-1).cpu().numpy(), out_lens.tolist()):
        chars = []
        prev_id = 0
        for char_id in char_ids[:length]:
            if char_id != prev_id and char_id != 0:
                chars.append(INDEX_2_CHAR[int(char_id)])
            prev_id = char_id
        texts.append(" ".join("".join(chars).split()))
    return texts


@torch.no_grad()
def evaluate(model, loader, ds, device, ctc):
    """Greedy transcriptions (in dataset order) and average CTC loss for one split."""
    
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
    
    model.train()
    return [preds[i] for i in range(len(ds))], total_loss / n_batches


# =============================== 2. training (+ validation) ===============================
def run_name():
    return (f"frac{TRAIN_FRACTION}_ep{EPOCHS}_lr{LR}_bs{BATCH_SIZE}_cnn{CNN_LAYERS}x{CNN_CHANNELS}"
            f"_L{GRU_LAYERS}_H{GRU_HIDDEN}_drop{DROPOUT}_seed{SEED}_{'test' if TEST else 'valid'}")


def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    """Resume an interrupted run. Return (first epoch to run, best WER)."""
    if not os.path.exists(path):
        return 0, float("inf")
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    print(f"resumed after epoch {checkpoint['epoch'] + 1}")
    return checkpoint["epoch"] + 1, checkpoint["best_wer"]


def train_one_epoch(model, loader, optimizer, scheduler, scaler, ctc, device, epoch):
    """One pass over the training data. Returns the average training loss."""
    model.train()
    start_time = time.time()
    running_loss = 0.0
    epoch_loss = 0.0

    for step, (x, x_lens, y, y_lens, _) in enumerate(loader, 1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits, out_lens = model(x, x_lens)
        loss = ctc(logits.float().log_softmax(-1).transpose(0, 1), y, out_lens, y_lens)
        
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        
        running_loss += loss.item()
        epoch_loss += loss.item()
        if step % LOG_EVERY == 0:
            per_batch = (time.time() - start_time) / step
            print(f"epoch {epoch + 1} step {step}/{len(loader)} loss {running_loss / LOG_EVERY:.3f} "
                    f"lr {scheduler.get_last_lr()[0]:.2e} {per_batch:.3f}s/batch, "
                    f"epoch ETA {per_batch * (len(loader) - step) / 60:.1f} min")
            running_loss = 0.0
    return epoch_loss / len(loader)

def append_log_row(path, row):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        

def train(run_dir, device, validate):
    """Train; if validate, evaluate on valid after every epoch and keep the best epoch as best.pt.
    Without validation the final epoch is saved as final.pt. Returns the path of the model to evaluate."""
    train_ds = ASRDataset("train")
    train_idx = subset_by_accent(train_ds.accents, TRAIN_FRACTION, SEED)
    train_loader = make_loader(train_ds, train_idx, shuffle=True)
    if validate:
        valid_ds = ASRDataset("valid")
        valid_loader = make_loader(valid_ds, np.arange(len(valid_ds)), shuffle=False)
    print(f"\ntrain: {len(train_idx)} clips ({train_ds.lengths[train_idx].sum() / 100 / 3600:.1f} h)"
          + (f", valid: {len(valid_ds)} clips" if validate else ", no validation (TEST = True)"))

    model = CNNBiGRU().to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=EPOCHS * len(train_loader),
                                                    pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    model_path = f"{run_dir}/{'best' if validate else 'final'}.pt"
    log_path, last_path = f"{run_dir}/log.csv", f"{run_dir}/last.pt"

    start_epoch, best_wer = load_checkpoint(last_path, model, optimizer, scheduler, scaler, device)
    
    for epoch in range(start_epoch, EPOCHS):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, ctc, device, epoch)

        row = {"epoch": epoch + 1, "train_loss": round(train_loss, 4)}
        line = f"== epoch {epoch + 1} done, train loss {row['train_loss']:.3f}"
        
        if validate:
            hyps, valid_loss = evaluate(model, valid_loader, valid_ds, device, ctc)
            refs = valid_ds.meta["text"].tolist()
            wer, cer = jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)
            row.update(valid_loss=round(valid_loss, 4), valid_wer=round(100 * wer, 2), valid_cer=round(100 * cer, 2))
            line += f", valid loss {valid_loss:.3f}, valid WER {100 * wer:.2f}%, valid CER {100 * cer:.2f}%"
            if wer < best_wer:
                best_wer = wer
                torch.save(model.state_dict(), model_path)
                line += "  (new best)"
        else:
            torch.save(model.state_dict(), model_path)

        row["minutes"] = round((time.time() - t0) / 60, 2)
        print(line + f"  [{row['minutes']:.1f} min]")

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_wer": best_wer}, last_path)
        append_log_row(log_path, row)

    plot_training(log_path, run_dir, validate)
    return model_path


def plot_training(log_path, run_dir, validate):
    """Training (and validation) loss per epoch; with validation, also WER/CER per epoch."""
    log = pd.read_csv(log_path)
    if validate:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    else:
        fig, axes = plt.subplots(1, 1, figsize=(6, 4))
    axes = np.atleast_1d(axes)
    loss_ax = axes[0]

    loss_ax.plot(log["epoch"], log["train_loss"], marker="o", label="train loss")
    loss_ax.set_ylabel("CTC loss")
    loss_ax.set_title("Training loss")

    if validate:
        loss_ax.plot(log["epoch"], log["valid_loss"], marker="o", label="validation loss")
        loss_ax.set_title("Training loss and validation loss")

        error_ax = axes[1]
        best = log.loc[log["valid_wer"].idxmin()]
        error_ax.plot(log["epoch"], log["valid_wer"], marker="o", color="tab:green", label="validation WER")
        error_ax.plot(log["epoch"], log["valid_cer"], marker="o", color="tab:purple", label="validation CER")
        error_ax.scatter([best["epoch"]], [best["valid_wer"]], s=140, facecolors="none", edgecolors="black",
                         label=f"best WER {best['valid_wer']:.2f}% (epoch {int(best['epoch'])})")
        error_ax.set_ylabel("error rate (%)")
        error_ax.set_title("Validation error rates")

    for ax in axes:
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    path = f"{run_dir}/training_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("saved", path)


# =============================== 3. results ===============================
def scores(refs, hyps):
    word_stats = jiwer.process_words(refs, hyps)
    num_words = word_stats.hits + word_stats.substitutions + word_stats.deletions
    exact_share = np.mean([ref == hyp for ref, hyp in zip(refs, hyps)])

    return {"clips": len(refs),
            "words": num_words,
            "WER_%": round(100 * word_stats.wer, 2),
            "CER_%": round(100 * jiwer.cer(refs, hyps), 2),
            "sub_%": round(100 * word_stats.substitutions / num_words, 2),
            "del_%": round(100 * word_stats.deletions / num_words, 2),
            "ins_%": round(100 * word_stats.insertions / num_words, 2),
            "exact_sentences_%": round(100 * exact_share, 1)}

def per_accent_table(meta, train_vocab):
    """One row per accent: scores, hours of audio, sentence length, speaking rate, unseen words."""
    
    rows = {}
    for accent, accent_rows in meta.groupby("accent"):
        words = [word for text in accent_rows["text"] for word in text.split()]
        rows[accent] = {**scores(accent_rows["text"].tolist(), accent_rows["prediction"].tolist()),
                        "hours": round(accent_rows["seconds"].sum() / 3600, 2),
                        "words_per_sentence": round(accent_rows["n_words"].mean(), 1),
                        "words_per_second": round((accent_rows["n_words"] / accent_rows["seconds"]).mean(), 2),
                        "unseen_words_%": round(100 * np.mean([word not in train_vocab for word in words]), 2)}
    return pd.DataFrame(rows).T.astype({"clips": int, "words": int}).sort_values("WER_%")


def report(split, model_path, run_dir, device):
    """Evaluate one model on one split and print/save everything the report needs."""
    ds = ASRDataset(split)
    model = CNNBiGRU().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    hyps, loss = evaluate(model, make_loader(ds, np.arange(len(ds)), shuffle=False), ds, device,
                          nn.CTCLoss(blank=0, zero_infinity=True))
    meta = ds.meta.copy()
    meta["prediction"] = hyps
    meta["seconds"] = ds.lengths * HOP_LENGTH / SAMPLE_RATE
    meta["n_words"] = meta["text"].str.split().str.len()
    train_vocab = set(" ".join(pd.read_csv(f"{FEAT_DIR}/train/meta.csv", keep_default_na=False)["text"]).split())

    overall = scores(meta["text"].tolist(), hyps)
    per_accent = per_accent_table(meta, train_vocab)

    avg_wer = per_accent["WER_%"].astype(float).mean()
    avg_cer = per_accent["CER_%"].astype(float).mean()

    # +1 = faster accents have higher WER, 0 = no relationship
    rate_corr = float(np.corrcoef(per_accent["words_per_second"].astype(float),
                                  per_accent["WER_%"].astype(float))[0, 1])


    pd.set_option("display.width", 250)
    print(f"\n==================== RESULTS on {split.upper()} ({model_path}) ====================")
    print(f"{overall['clips']} clips, {overall['words']} words, CTC loss {loss:.3f}")
    print(f"Overall WER {overall['WER_%']:.2f}%   CER {overall['CER_%']:.2f}%   "
          f"(substitutions {overall['sub_%']}%, deletions {overall['del_%']}%, insertions {overall['ins_%']}%)")
    print(f"Average of the per-accent WERs {avg_wer:.2f}%   "
          f"CER {avg_cer:.2f}%")
    print(f"Sentences recognized exactly: {overall['exact_sentences_%']}%")
    print(f"Correlation between speaking rate and WER across accents: r = {rate_corr:.2f}")
    print("\nPer accent (sorted by WER):")
    print(per_accent.to_string())
    print("\nExamples (2 per accent):")
    for accent, accent_rows in meta.groupby("accent"):
        for _, row in accent_rows.sample(min(2, len(accent_rows)), random_state=0).iterrows():
            print(f"[{accent}]\n   REF: {row['text']}\n   HYP: {row['prediction']}")

    meta[["id", "accent", "speaker", "text", "prediction"]].to_csv(f"{run_dir}/{split}_predictions.csv", index=False)
    per_accent.to_csv(f"{run_dir}/{split}_per_accent.csv")
    with open(f"{run_dir}/{split}_summary.json", "w") as f:
        json.dump({"split": split, "model": model_path, "ctc_loss": round(loss, 4), "overall": overall,
                   "average_per_accent_WER_%": round(avg_wer, 2),
                   "average_per_accent_CER_%": round(avg_cer, 2),
                   "rate_vs_WER_correlation": round(rate_corr, 2)}, f, indent=2)
    plot_per_accent(per_accent, overall, run_dir, split)
    print(f"\nSaved {run_dir}/{split}_predictions.csv, {split}_per_accent.csv, {split}_summary.json, "
          f"{split}_per_accent.png")


def plot_per_accent(per_accent, overall, run_dir, split):
    pa = per_accent.sort_values("WER_%")
    x = np.arange(len(pa))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.bar(x - 0.2, pa["WER_%"].astype(float), 0.4, label="WER")
    ax1.bar(x + 0.2, pa["CER_%"].astype(float), 0.4, label="CER")
    ax1.axhline(overall["WER_%"], color="tab:blue", linestyle="--", linewidth=1, label=f"overall WER {overall['WER_%']}%")
    ax1.set_xticks(x, [a.title() for a in pa.index], rotation=30)
    ax1.set_ylabel("error rate (%)")
    ax1.set_ylim(0, float(pa["WER_%"].astype(float).max()) * 1.3)
    ax1.set_title(f"{split.title()} WER and CER per accent")
    ax1.legend(loc="upper left", ncol=3, fontsize=8)
    ax1.grid(alpha=0.3, axis="y")

    ax2.scatter(pa["words_per_second"].astype(float), pa["WER_%"].astype(float))
    for accent, r in pa.iterrows():
        ax2.annotate(accent.title(), (float(r["words_per_second"]), float(r["WER_%"])),
                     textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax2.set_xlabel("speaking rate (words per second)")
    ax2.set_ylabel("WER (%)")
    ax2.set_title("Speaking rate vs WER per accent")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{run_dir}/{split}_per_accent.png", dpi=150)
    plt.close(fig)


# =============================== main ===============================
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    # 1. load + preprocess, example CNN input
    prepare_data()
    # outputs go next to the model: the reused checkpoint's folder, or a new run folder
    run_dir = os.path.dirname(REUSE_CHECKPOINT) if REUSE_CHECKPOINT else f"{RUNS_DIR}/{run_name()}"
    os.makedirs(run_dir, exist_ok=True)
    print("run folder:", run_dir)
    plot_logmel_example(out_dir=run_dir)

    # 2. fork: train + validate, or train + test
    validate = not TEST
    if REUSE_CHECKPOINT:
        model_path = REUSE_CHECKPOINT
        print(f"\nREUSE_CHECKPOINT set: skipping training, using {model_path}")
    else:
        model_path = train(run_dir, device, validate)

    # 3. results on the chosen split
    report("test" if TEST else "valid", model_path, run_dir, device)


if __name__ == "__main__":
    main()