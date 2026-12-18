import numpy as np
import sounddevice as sd
import torch

import fpcode as asr

CHECKPOINT = "runs/frac1.0_ep30_lr0.0005_bs32_cnn4x32_L6_H384_drop0.2_seed0_test/final.pt"
SECONDS = 5
MIC_DEVICE = None

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = asr.CNNBiGRU().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    stats = np.load(f"{asr.FEAT_DIR}/norm_stats.npz")
    mean, std = stats["mean"].astype(np.float32), stats["std"].astype(np.float32)

    if MIC_DEVICE is not None:
        sd.default.device = (MIC_DEVICE, None)
    print(f"Model loaded on {device}. Microphone: {sd.query_devices(kind='input')['name']}")

    while True:
        if input(f"\nPress Enter to record {SECONDS} s (or type q to quit): ").strip().lower() == "q":
            break
        print("Recording... speak now")
        y = sd.rec(int(SECONDS * asr.SAMPLE_RATE), samplerate=asr.SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        y = y[:, 0]
        if np.abs(y).max() < 1e-3:
            print("   (no sound recorded - check the microphone)")
            continue

        feats = (asr.log_mel(y).astype(np.float32) - mean) / std
        with torch.no_grad():
            logits, out_lens = model(torch.from_numpy(feats).unsqueeze(0).to(device), torch.tensor([len(feats)]))
        print("   Transcription:", asr.greedy_decode(logits.float(), out_lens)[0])


if __name__ == "__main__":
    main()