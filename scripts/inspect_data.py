"""Read-only inspection of the raw data. Changes nothing on disk."""
import json
from collections import Counter
from pathlib import Path

import soundfile as sf  # pip install soundfile

# Paths (relative to the project root) 
ROOT = Path(__file__).resolve().parents[1]
LABELS_FILE = ROOT / "data/raw/labels/filtered_ch_de_transcribed_phonetic_v1.json"
AUDIO_DIR = ROOT / "data/raw/audio"
TEST_IDS_FILE = ROOT / "data/splits/test_ids_fixed.txt"
DIALECTS = ["ag", "be", "bs", "gr", "lu", "sg", "vs", "zh"]

# 1. Label file 
with open(LABELS_FILE, encoding="utf-8") as f:
    sentences = json.load(f)
ids = [s["id"] for s in sentences]
print(f"Sentences in label file: {len(sentences)}")
print(f"Unique ids:              {len(set(ids))}")

# 2. Test ids 
with open(TEST_IDS_FILE, encoding="utf-8") as f:
    test_ids = {int(line) for line in f if line.strip()}
print(f"Test ids: {len(test_ids)} | not found in label file: {len(test_ids - set(ids))}")

# 3. Empty or missing phonetic labels, per dialect 
for d in DIALECTS:
    key = f"ch_{d}_phonetic"
    empty = sum(1 for s in sentences if not s.get(key, "").strip())
    print(f"{d}: empty or missing phonetic labels: {empty}")

# 4. Audio files: existence and format
missing = []
formats = Counter()
for s in sentences:
    for d in DIALECTS:
        wav = AUDIO_DIR / d / f"ch_{d}_{s['id']:04d}.wav"
        if not wav.exists():
            missing.append(wav.name)
            continue
        info = sf.info(wav)  # reads the header only, not the sound
        formats[(info.samplerate, info.channels)] += 1

print(f"Missing audio files: {len(missing)} (first ones: {missing[:10]})")
for (sr, ch), n in formats.items():
    print(f"Format {sr} Hz, {ch} channel(s): {n} files")

# 5. Audio files on disk, per dialect (includes files not in the label file) 
for d in DIALECTS:
    print(f"{d}: {len(list((AUDIO_DIR / d).glob('*.wav')))} wav files on disk")