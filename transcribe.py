import sys

import librosa
import numpy as np
import sounddevice as sd
import torch

import training as train   # model settings at the top of training.py must match the checkpoint

SAMPLE_RATE = 16_000
N_FFT, WIN_LENGTH, HOP_LENGTH, N_MELS = 512, 400, 160, 80   # same as preprocess.py


def main():
    # usage: python mic_transcribe.py <path to best.pt> [seconds per recording, default 5]
    ckpt_path = sys.argv[1]
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = train.CNNBiGRU().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    stats = np.load(f"{train.FEAT_DIR}/norm_stats.npz")
    mean, std = stats["mean"].astype(np.float32), stats["std"].astype(np.float32)

    sd.default.device = (2, None)   # 3 = input device number from "python -m sounddevice"; None keeps the default output

    while True:
        if input(f"\nPress Enter to record {seconds:.0f} s (or type q to quit): ").strip().lower() == "q":
            break
        print("Recording... speak now")
        y = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        y = y[:, 0]

        mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT, win_length=WIN_LENGTH,
                                             hop_length=HOP_LENGTH, n_mels=N_MELS)
        feats = librosa.power_to_db(mel).T.astype(np.float16).astype(np.float32)
        feats = (feats - mean) / std

        with torch.no_grad():
            x = torch.from_numpy(feats).unsqueeze(0).to(device)
            logits, out_lens = model(x, torch.tensor([len(feats)]))
        print("Model heard:", train.greedy_decode(logits.float(), out_lens)[0])


if __name__ == "__main__":
    main()