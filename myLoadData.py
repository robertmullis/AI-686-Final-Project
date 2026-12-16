import io
import re
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

IN_DIR = "accented_english/data"  # folder with the train-*, valid-*, test-* parquet files
OUT_DIR = "data"                  # cleaned splits written here; preprocess.py reads from this folder
MIN_SEC, MAX_SEC = 1.0, 16.0      # duration filter, applied to the training split only
ALLOWED = set(" 'abcdefghijklmnopqrstuvwxyz")
NUM_PROC = 4


def normalize(text):
    text = re.sub(r"[^a-z' ]", " ", text.lower())
    return " ".join(text.split())


def add_duration(batch):
    batch["duration"] = [sf.info(io.BytesIO(a["bytes"])).duration for a in batch["audio"]]
    return batch


def add_text(batch):
    batch["text"] = [normalize(t) for t in batch["transcription"]]
    return batch


def hours(ds):
    return sum(ds["duration"]) / 3600


def main():
    splits = {}
    for split in ["train", "valid", "test"]:
        ds = load_dataset("parquet", data_files=f"{IN_DIR}/{split}*.parquet", split="train")
        ds = ds.cast_column("audio", Audio(decode=False))
        ds = ds.map(add_duration, batched=True, num_proc=NUM_PROC)
        ds = ds.map(add_text, batched=True, num_proc=NUM_PROC)
        splits[split] = ds
        odd = {c for t in ds["transcription"] for c in t.lower()} - ALLOWED
        print(f"{split}: {len(ds)} clips, {hours(ds):.1f} h, accents {sorted(set(ds['accent']))}")
        print(f"  characters removed by normalization: {sorted(odd)}")

    print("train duration percentiles (1, 25, 50, 75, 99):",
          np.round(np.percentile(splits["train"]["duration"], [1, 25, 50, 75, 99]), 2))

    train_texts = set(splits["train"]["text"])
    for split in ["valid", "test"]:
        before = len(splits[split])
        splits[split] = splits[split].filter(lambda t: t != "" and t not in train_texts,
                                             input_columns="text")
        print(f"{split}: removed {before - len(splits[split])} clips whose text occurs in train")

    before = len(splits["train"])
    splits["train"] = splits["train"].filter(
        lambda d, t: MIN_SEC <= d <= MAX_SEC and t != "", input_columns=["duration", "text"])
    print(f"train: kept {len(splits['train'])} of {before} clips after the {MIN_SEC}-{MAX_SEC}s filter")

    for split, ds in splits.items():
        ds = ds.cast_column("audio", Audio(sampling_rate=16_000))
        print(f"{split} final: {len(ds)} clips, {hours(ds):.1f} h")
        ds.save_to_disk(f"{OUT_DIR}/{split}")


if __name__ == "__main__":
    main()