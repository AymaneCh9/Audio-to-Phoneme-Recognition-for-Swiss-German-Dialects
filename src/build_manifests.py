"""Build the train and test manifests: one row per recording (sentence x dialect)."""
import csv
import json
from pathlib import Path

# Settings 
ROOT = Path(__file__).resolve().parents[1]
LABELS_FILE = ROOT / "data/raw/labels/filtered_ch_de_transcribed_phonetic_v1.json"
TEST_IDS_FILE = ROOT / "data/splits/test_ids_fixed.txt"
AUDIO_16K_DIR = ROOT / "data/processed/audio_16k"
OUT_DIR = ROOT / "data/processed"
DIALECTS = ["ag", "be", "bs", "gr", "lu", "sg", "vs", "zh"]
COLUMNS = ["id", "dialect", "thema", "audio_path", "phonetic"]

# 1. Load the labels and the test ids 
with open(LABELS_FILE, encoding="utf-8") as f:
    sentences = json.load(f)
with open(TEST_IDS_FILE, encoding="utf-8") as f:
    test_ids = {int(line) for line in f if line.strip()}

# 2. One row per (sentence, dialect), sorted into train or test 
train_rows, test_rows, missing = [], [], []
for s in sentences:
    for d in DIALECTS:
        audio = AUDIO_16K_DIR / d / f"ch_{d}_{s['id']:04d}.wav"
        if not audio.exists():
            missing.append(audio)
            continue
        row = {
            "id": s["id"],
            "dialect": d,
            "thema": s["thema"],
            "audio_path": audio.relative_to(ROOT).as_posix(),
            "phonetic": s[f"ch_{d}_phonetic"],  
        }
        if s["id"] in test_ids:
            test_rows.append(row)
        else:
            train_rows.append(row)

# 3. Checks: stop with an error if anything is off 
assert not missing, f"{len(missing)} converted audio files missing, e.g. {missing[:3]}"
assert len(test_rows) == len(test_ids) * len(DIALECTS), "Wrong number of test rows"
assert len(train_rows) + len(test_rows) == len(sentences) * len(DIALECTS), "Rows lost"
assert not ({r["id"] for r in train_rows} & {r["id"] for r in test_rows}), "Train/test overlap"

# 4. Write the two manifests as CSV files
for name, rows in [("train", train_rows), ("test", test_rows)]:
    with open(OUT_DIR / f"manifest_{name}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

print(f"Train rows: {len(train_rows)} | Test rows: {len(test_rows)}")