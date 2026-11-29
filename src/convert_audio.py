"""Convert the subset's audio from 22,050 Hz to 16,000 Hz, once.

Reads:  data/raw/audio/<dialect>/ch_<dialect>_<id>.wav           (22,050 Hz, mono)
Writes: data/processed/audio_16k/<dialect>/ch_<dialect>_<id>.wav (16,000 Hz, mono)
The raw files are never modified.
"""
import json
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly  # pip install scipy

# Settings 
ROOT = Path(__file__).resolve().parents[1]
LABELS_FILE = ROOT / "data/raw/labels/filtered_ch_de_transcribed_phonetic_v1.json"
IN_DIR = ROOT / "data/raw/audio"
OUT_DIR = ROOT / "data/processed/audio_16k"
DIALECTS = ["ag", "be", "bs", "gr", "lu", "sg", "vs", "zh"]
SR_IN, SR_OUT = 22_050, 16_000
SUBTYPE = "PCM_16"  # 16-bit 

# Resampling ratio: 16,000 / 22,050 = 320 / 441 
g = gcd(SR_OUT, SR_IN)
UP, DOWN = SR_OUT // g, SR_IN // g

# List of files to convert: only the subset (2,529 sentences x 8 dialects) 
with open(LABELS_FILE, encoding="utf-8") as f:
    sentences = json.load(f)
files = [(d, s["id"]) for s in sentences for d in DIALECTS]

start = time.time()
converted = skipped = 0
for i, (d, sid) in enumerate(files, start=1):
    name = f"ch_{d}_{sid:04d}.wav"
    src = IN_DIR / d / name
    dst = OUT_DIR / d / name

    # Already converted in an earlier run: skip it
    if dst.exists():
        skipped += 1
        continue

    # Read as decimals
    audio, sr = sf.read(src, dtype="float32")
    if sr != SR_IN:
        raise ValueError(f"{src}: expected {SR_IN} Hz, got {sr} Hz")

    # Resample, then keep values inside [-1, 1]
    audio_16k = resample_poly(audio, UP, DOWN)
    audio_16k = np.clip(audio_16k, -1.0, 1.0)

    # Write to a temporary file, then rename it to its final name
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    sf.write(tmp, audio_16k, SR_OUT, subtype=SUBTYPE, format="WAV")
    tmp.replace(dst)
    converted += 1

    if i % 1000 == 0:
        print(f"{i}/{len(files)} files done ({time.time() - start:.0f} s)")

print(f"Converted: {converted} | Skipped (already done): {skipped} | "
      f"Total time: {time.time() - start:.0f} s")