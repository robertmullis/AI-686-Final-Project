import io
import os
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from datasets import Audio, load_from_disk

SAMPLE_RATE = 16_000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 80
DATA_DIR = "data"      # cleaned splits written by load_data.py
OUT_DIR = "features"

ACCENTS = ['AMERICAN', 'BRITISH', 'CHINESE', 'INDIAN', 'JAPANESE', 'KOREAN', 'PORTUGUESE', 'RUSSIAN']
CHARS = " 'abcdefghijklmnopqrstuvwxyz"
ACCENT_2_INDEX = {a: i for i, a in enumerate(ACCENTS)}
CHAR_2_INDEX = {c: i + 1 for i, c in enumerate(CHARS)}  # index 0 is the CTC blank
NUM_CLASSES = len(CHARS) + 1


def encode_text(text):
    return [CHAR_2_INDEX[c] for c in text]


def load_audio(audio_bytes):
    y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)  # stereo to mono
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    return y


def get_log_mel(y):
    mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT, win_length=WIN_LENGTH,
                                         hop_length=HOP_LENGTH, n_mels=N_MELS)
    return librosa.power_to_db(mel).T.astype(np.float16)


def preprocess_split(split):
    split_dir = f"{OUT_DIR}/{split}"
    os.makedirs(split_dir, exist_ok=True)
    dataset = load_from_disk(f"{DATA_DIR}/{split}").cast_column("audio", Audio(decode=False))
    n = len(dataset)

    # All clips are stored back to back in one (total_frames, N_MELS) array.
    # Clip i is features[offsets[i]:offsets[i+1]].
    capacity = sum(round(d * SAMPLE_RATE) // HOP_LENGTH + 1 for d in dataset["duration"]) + 2 * n
    feats = np.lib.format.open_memmap(f"{split_dir}/features.npy", mode="w+",
                                      dtype=np.float16, shape=(capacity, N_MELS))
    offsets = np.zeros(n + 1, dtype=np.int64)
    accents = np.zeros(n, dtype=np.int64)
    targets = []

    for i, entry in enumerate(dataset):
        log_mel = get_log_mel(load_audio(entry["audio"]["bytes"]))
        start, end = offsets[i], offsets[i] + len(log_mel)
        assert end <= capacity, "feature array too small"
        feats[start:end] = log_mel
        offsets[i + 1] = end
        accents[i] = ACCENT_2_INDEX[entry["accent"]]
        targets.append(encode_text(entry["text"]))
        if i % 5000 == 0:
            print(f"  {split}: {i}/{n}")

    feats.flush()
    np.save(f"{split_dir}/offsets.npy", offsets)
    np.save(f"{split_dir}/accents.npy", accents)
    np.save(f"{split_dir}/targets.npy", np.concatenate(targets).astype(np.int64))
    np.save(f"{split_dir}/target_offsets.npy", np.cumsum([0] + [len(t) for t in targets]))
    pd.DataFrame({"id": dataset["id"], "accent": dataset["accent"], "text": dataset["text"]}) \
        .to_csv(f"{split_dir}/meta.csv", index=False)
    print(f"{split}: {n} clips, {offsets[-1]} frames")
    return feats, offsets[-1]


def norm_stats(features, total_frames, chunk=1_000_000):
    band_sum = np.zeros(N_MELS)
    band_sq_sum = np.zeros(N_MELS)
    for a in range(0, total_frames, chunk):
        frames = features[a:min(a + chunk, total_frames)].astype(np.float64)
        band_sum += frames.sum(axis=0)
        band_sq_sum += (frames ** 2).sum(axis=0)
    mean = band_sum / total_frames
    std = np.sqrt(band_sq_sum / total_frames - mean ** 2)
    np.savez(f"{OUT_DIR}/norm_stats.npz", mean=mean, std=std)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    train_features, train_frames = preprocess_split("train")
    norm_stats(train_features, train_frames)
    preprocess_split("valid")
    preprocess_split("test")