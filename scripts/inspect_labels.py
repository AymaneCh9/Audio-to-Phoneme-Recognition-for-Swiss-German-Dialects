"""Read-only inventory of the IPA characters in the two manifests."""
import csv
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = {
    "train": ROOT / "data/processed/manifest_train.csv",
    "test": ROOT / "data/processed/manifest_test.csv",
}

# 1. Count every character, separately for train and test 
counts = {}
for name, path in MANIFESTS.items():
    c = Counter()
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            c.update(row["phonetic"])
    counts[name] = c

# 2. Print one line per character, most frequent first 
all_chars = counts["train"] + counts["test"]
print(f"{'char':<8}{'code':<10}{'train':>8}{'test':>8}  name")
for ch, n in all_chars.most_common():
    print(f"{ch!r:<8}U+{ord(ch):04X}    {counts['train'][ch]:>8}{counts['test'][ch]:>8}"
          f"  {unicodedata.name(ch, '(no name)')}")

# 3. Symbols the model could never learn from the training set 
only_test = set(counts["test"]) - set(counts["train"])
print("Characters in test but never in train:", only_test or "none")