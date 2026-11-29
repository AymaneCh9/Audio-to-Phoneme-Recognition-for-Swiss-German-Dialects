import json
from collections import Counter
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
LABELS_FILE = ROOT / "data/raw/labels/filtered_ch_de_transcribed_phonetic_v1.json"
AUDIO_DIR = ROOT / "data/raw/audio"
DIALECTS = ["ag", "be", "bs", "gr", "lu", "sg", "vs", "zh"]

with open(LABELS_FILE, encoding="utf-8") as f:
    sentences = json.load(f)

subtypes = Counter()
max_abs = 0.0
for s in sentences:
    for d in DIALECTS:
        wav = AUDIO_DIR / d / f"ch_{d}_{s['id']:04d}.wav"
        subtypes[sf.info(wav).subtype] += 1
        audio, _ = sf.read(wav, dtype="float32")
        max_abs = max(max_abs, float(np.abs(audio).max()))

print("Storage types:", dict(subtypes))
print("Largest absolute value:", max_abs)