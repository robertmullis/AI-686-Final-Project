import os
import librosa
import numpy as np
from datasets import load_from_disk

SAMPLE_RATE = 16_000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 80
OUT_DIR = "features" 

ACCENTS = ['AMERICAN', 'BRITISH', 'CHINESE', 'INDIAN', 'JAPANESE', 'KOREAN', 'PORTUGUESE', 'RUSSIAN']
CHARS = " 'abcdefghijklmnopqrstuvwxyz"
ACCENT_2_Index = {d: i for i, d in enumerate(ACCENTS)}
CHAR_2_Index = {c: i + 1 for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1

def encode_text(text):
    return [CHAR_2_Index[c] for c in text]

def get_log_mel(y):
    mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT, win_length=WIN_LENGTH, 
                                             hop_length=HOP_LENGTH, n_mels=N_MELS)
    return librosa.power_to_db(mel).T


def preprocess_split(split, max_frames, max_chars):
    split_dir = f"{OUT_DIR}/{split}"
    os.makedirs(split_dir, exist_ok=True)

    dataset = load_from_disk(f"data/{split}")
    num_clips = len(dataset)

    feats = np.lib.format.open_memmap(f"{split_dir}/features.npy", mode="w+",
                                      dtype=np.float16, shape=(num_clips,max_frames, N_MELS))

    accents = np.zeros(num_clips, dtype=np.int64)
    lengths = np.zeros(num_clips, dtype=np.int64)

    targets = np.zeros((num_clips, max_chars), dtype=np.int64)
    target_lengths = np.zeros(num_clips, dtype=np.int64)

    for i in range(num_clips):
        entry = dataset[i]
        log_mel = get_log_mel(np.asarray(entry["audio"]["array"], dtype=np.float32))

        feats[i, :len(log_mel)] = log_mel
        lengths[i] = len(log_mel)
        accents[i] = ACCENT_2_Index[entry["accent"]]

        char_ids = encode_text(entry["transcription"])
        targets[i, :len(char_ids)] = char_ids
        target_lengths[i] = len(char_ids)

    feats.flush()
    np.save(f"{split_dir}/lengths.npy", lengths)
    np.save(f"{split_dir}/accents.npy", accents)
    np.save(f"{split_dir}/targets.npy", targets)
    np.save(f"{split_dir}/target_lengths.npy", target_lengths)
    print(f"{split}: {num_clips} clips")
    return feats, lengths

def find_max_frames(splits=("train", "valid", "test")):
    longest = max(max(load_from_disk(f"data/{split}")["duration"]) for split in splits)
    return round(longest * SAMPLE_RATE) // HOP_LENGTH + 1


def find_max_chars(splits=("train", "valid", "test")):
    return max(max(len(text) for text in load_from_disk(f"data/{split}")["transcription"])
               for split in splits)

def norm_stats(features, lengths):
    band_sum = np.zeros(N_MELS)
    band_sq_sum = np.zeros(N_MELS)

    for i in range(len(features)):
        frames = features[i, :lengths[i]].astype(np.float64)
        band_sum += frames.sum(axis=0)
        band_sq_sum += (frames ** 2).sum(axis=0)

    total_frames = lengths.sum()
    mean = band_sum / total_frames
    std = np.sqrt(band_sq_sum / total_frames - mean ** 2)
    np.savez(f"{OUT_DIR}/norm_stats.npz", mean=mean, std=std)

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    max_frames = find_max_frames()
    max_chars = find_max_chars()
    print(f"Padding every clip to {max_frames} frames")
    print(f"Padding every transcription to {max_chars} characters")

    train_features, train_lengths = preprocess_split("train", max_frames, max_chars)
    norm_stats(train_features, train_lengths)
    preprocess_split("valid", max_frames, max_chars)
    preprocess_split("test", max_frames, max_chars)


