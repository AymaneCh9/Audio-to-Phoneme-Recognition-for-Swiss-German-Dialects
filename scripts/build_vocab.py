"""Build the output vocabulary from the TRAINING labels only,
then check that every validation character is covered by it."""

import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_MANIFEST = ROOT / "data/processed/manifest_train.csv"
VAL_MANIFEST = ROOT / "data/processed/manifest_val.csv"
OUT_FILE = ROOT / "data/vocab/train_vocab.json"

# 1. Count every character of the training labels
counts = Counter()
with open(TRAIN_MANIFEST, encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        counts.update(row["phonetic"])

# 2. The symbols: every character seen in training, except the space 
symbols = sorted(ch for ch in counts if ch != " ")

# 3. Special entries first, then the symbols, each with its number 
special = ["<pad>", "<unk>"]
vocab = {token: i for i, token in enumerate(special + symbols)}

# 4. Save, keeping IPA symbols readable
with open(OUT_FILE, "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)

# 5. Summary to check 
print(f"Vocabulary size: {len(vocab)} ({len(special)} special + {len(symbols)} symbols)")
for token, i in vocab.items():
    code = f"U+{ord(token):04X}" if len(token) == 1 else ""
    name = unicodedata.name(token, "") if len(token) == 1 else "(special)"
    print(f"{i:>3}  {token!r:<8} {code:<8} {name}")

# 6. Check: is every validation character covered by the vocabulary ?
val_counts = Counter()
with open(VAL_MANIFEST, encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        val_counts.update("".join(row["phonetic"].split()))

missing = {ch: n for ch, n in val_counts.items() if ch not in vocab}
print("\nVocabulary built from the training labels only.")
print(f"Validation check: {len(val_counts)} distinct characters, "
      f"missing from the vocabulary: {missing or 'none'}")    