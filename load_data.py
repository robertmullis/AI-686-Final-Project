import io
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

def add_duration(batch):
    batch["duration"] = [sf.info(io.BytesIO(audio["bytes"])).duration for audio in batch["audio"]]
    return batch

splits = {}
for split in ["train", "valid", "test"]:
    dataset = load_dataset("pengyizhou/accented_english", split=split)
    dataset = dataset.cast_column("audio", Audio(decode=False))
    splits[split] = dataset.map(add_duration, batched=True, num_proc=8)

low_thresh, high_thresh = np.percentile(splits["train"]["duration"], [25,75])
print(f"Audio Duration Threshold: {low_thresh:.2f}s - {high_thresh:.2f}s")

for split, dataset in splits.items():
    kept = dataset.filter(lambda d: low_thresh <= d <= high_thresh, input_columns="duration", num_proc=8)
    kept = kept.cast_column("audio", Audio(sampling_rate=16_000))
    print(f"{split}: kept {len(kept)} of {len(dataset)} clips ({(len(kept)/len(dataset))*100:.2f}%)")
    kept.save_to_disk(f"data/{split}")
