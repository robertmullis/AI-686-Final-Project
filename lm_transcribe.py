import json
import os
import sys

import librosa
import numpy as np
import sounddevice as sd
import torch

import training as train                     # model settings at the top of training.py must match the checkpoint
from decode_lm import build_decoder, greedy

SAMPLE_RATE = 16_000
N_FFT, WIN_LENGTH, HOP_LENGTH, N_MELS = 512, 400, 160, 80   # same as preprocess.py
BEAM = 100
DEFAULT_CKPT = "runs/frac1.0_ep30_lr0.0005_bs32_cnn4x32_L6_H384_drop0.2_seed0/best.pt"


def main():
    # usage: python mic_transcribe_lm.py [path to best.pt] [seconds per recording, default 5]
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CKPT
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = train.CNNBiGRU().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    stats = np.load(f"{train.FEAT_DIR}/norm_stats.npz")
    mean, std = stats["mean"].astype(np.float32), stats["std"].astype(np.float32)

    # language model weights chosen on valid by decode_lm.py
    alpha, beta = 0.7, 2.0
    if os.path.exists("lm/test_summary_lm.json"):
        best = json.load(open("lm/test_summary_lm.json"))["best_on_valid"]
        alpha, beta = best["alpha"], best["beta"]
    print("loading language model (about a minute)...")
    decoder = build_decoder(True, alpha=alpha, beta=beta)
    print(f"ready (alpha {alpha}, beta {beta})")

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
        feats = (librosa.power_to_db(mel).T.astype(np.float16).astype(np.float32) - mean) / std
        with torch.no_grad():
            logits, out_lens = model(torch.from_numpy(feats).unsqueeze(0).to(device), torch.tensor([len(feats)]))
        log_probs = logits.float().log_softmax(-1)[0, :out_lens[0]].cpu().numpy()

        print("   greedy (no LM):", greedy(log_probs))
        print("   with LM:       ", decoder.decode(log_probs, beam_width=BEAM))


if __name__ == "__main__":
    main()