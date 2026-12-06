"""Build the train, validation and test manifests: one row per recording (sentence x dialect)."""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

# Settings 
ROOT = Path(__file__).resolve().parents[1]
LABELS_FILE = ROOT / "data/raw/labels/filtered_ch_de_transcribed_phonetic_v1.json"
TEST_IDS_FILE = ROOT / "data/splits/test_ids_fixed.txt"
AUDIO_16K_DIR = ROOT / "data/processed/audio_16k"
OUT_DIR = ROOT / "data/processed"
DIALECTS = ["ag", "be", "bs", "gr", "lu", "sg", "vs", "zh"]
COLUMNS = ["id", "dialect", "thema", "audio_path", "phonetic"]
VAL_FRACTION = 0.10
SEED = 2026

# 1. Load the labels and the test ids 
with open(LABELS_FILE, encoding="utf-8") as f:
    sentences = json.load(f)
with open(TEST_IDS_FILE, encoding="utf-8") as f:
    test_ids = {int(line) for line in f if line.strip()}

# 2. Choose the validation ids: 10% of the training sentences of each topic 
train_ids_by_topic = defaultdict(list)
for s in sentences:
    if s["id"] not in test_ids:
        train_ids_by_topic[s["thema"]].append(s["id"])

rng = random.Random(SEED)
val_ids = set()
for topic in sorted(train_ids_by_topic):
    ids = sorted(train_ids_by_topic[topic])
    k = round(len(ids) * VAL_FRACTION)
    val_ids.update(rng.sample(ids, k))

# 3. One row per (sentence, dialect), sorted into train, val or test 
rows = {"train": [], "val": [], "test": []}
missing = []
for s in sentences:
    if s["id"] in test_ids:
        split = "test"
    elif s["id"] in val_ids:
        split = "val"
    else:
        split = "train"
    for d in DIALECTS:
        audio = AUDIO_16K_DIR / d / f"ch_{d}_{s['id']:04d}.wav"
        if not audio.exists():
            missing.append(audio)
            continue
        rows[split].append({
            "id": s["id"],
            "dialect": d,
            "thema": s["thema"],
            "audio_path": audio.relative_to(ROOT).as_posix(),
            "phonetic": s[f"ch_{d}_phonetic"],  # kept exactly as in the label file
        })

# 4. Checks
assert not missing, f"{len(missing)} converted audio files missing, e.g. {missing[:3]}"
assert len(rows["test"]) == len(test_ids) * len(DIALECTS), "Wrong number of test rows"
assert len(rows["val"]) == len(val_ids) * len(DIALECTS), "Wrong number of val rows"
assert sum(len(r) for r in rows.values()) == len(sentences) * len(DIALECTS), "Rows lost"
ids = {name: {r["id"] for r in split_rows} for name, split_rows in rows.items()}
assert not (ids["train"] & ids["val"]), "Train/val overlap"
assert not (ids["train"] & ids["test"]), "Train/test overlap"
assert not (ids["val"] & ids["test"]), "Val/test overlap"

# 5. Write the three manifests 
for name, split_rows in rows.items():
    with open(OUT_DIR / f"manifest_{name}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(split_rows)

for name, split_rows in rows.items():
    print(f"{name:>5}: {len(ids[name]):>4} sentences | {len(split_rows):>5} rows")