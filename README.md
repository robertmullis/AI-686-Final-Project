# AI-686-Final-Project

**Automatic Speech Recognition for Speakers with Heavy Accents Using a Hybrid CNN-BiGRU Model**  

*Michael Tesis & Robert Mullis*

---

## Setup
Requires Python 3.12 and FFmpeg 7 (used by torchcodec to decode audio).

```bash
conda create -p ~/venvs/accent-env -c conda-forge python=3.12 "ffmpeg=7"
conda activate ~/venvs/accent-env
pip install -r requirements.txt
```

**Steps:**
1. Load Dataset:
```bash
cd ~/AI-686-Final-Project/
python load_data.py
```

2. Preprocess:
```bash
cd ~/AI-686-Final-Project/
python preprocess.py
```