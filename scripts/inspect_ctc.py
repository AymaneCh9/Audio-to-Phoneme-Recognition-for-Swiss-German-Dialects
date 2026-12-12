"""Check whether every recording has enough frames
for CTC to align its target transcription.

Run from the project root:
python -m src.inspect_ctc
"""

import csv
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from transformers import Wav2Vec2Config

from src.dataset import read_manifest
from src.labels import LabelCodec, load_vocab


ROOT = Path(__file__).resolve().parents[1]

STARTING_MODELS = (
    "facebook/wav2vec2-xlsr-53-espeak-cv-ft",
    "facebook/wav2vec2-large-xlsr-53",
)

OUT_FILE = ROOT / "data/processed/ctc_check.csv"


def cnn_frames(n_samples, kernels, strides):
    """Calculate the number of output frames."""

    for k, s in zip(kernels, strides):
        n_samples = (n_samples - k) // s + 1

    return n_samples


# 1. Load the CNN configurations

configs = [
    Wav2Vec2Config.from_pretrained(m)
    for m in STARTING_MODELS
]

kernels = configs[0].conv_kernel
strides = configs[0].conv_stride

# Check that both models use the same CNN architecture

for c in configs[1:]:
    if (c.conv_kernel, c.conv_stride) != (kernels, strides):
        raise RuntimeError(
            "The starting models have different CNNs"
        )

assert cnn_frames(16000, kernels, strides) == 49


# 2. Inspect the recordings

codec = LabelCodec(load_vocab())
all_rows = []

for split in ("train", "val"):

    stats = defaultdict(
        lambda: {
            "n": 0,
            "invalid": 0,
            "min_margin": None,
        }
    )

    rows = read_manifest(
        ROOT / f"data/processed/manifest_{split}.csv"
    )

    for row in rows:

        # Available audio frames
        n_samples = sf.info(
            ROOT / row["audio_path"]
        ).frames

        frames = cnn_frames(
            n_samples, kernels, strides
        )

        # Encode the reference transcription
        ids = codec.encode(row["phonetic"])

        # Count adjacent repeated tokens
        repeats = sum(
            x == y
            for x, y in zip(ids, ids[1:])
        )

        # Minimum number of frames required by CTC
        needed = len(ids) + repeats

        margin = frames - needed

        for key in ("all", row["dialect"]):

            st = stats[key]

            st["n"] += 1
            st["invalid"] += margin < 0

            if st["min_margin"] is None:
                st["min_margin"] = margin
            else:
                st["min_margin"] = min(
                    st["min_margin"], margin
                )

        all_rows.append({
            "split": split,
            "id": row["id"],
            "dialect": row["dialect"],
            "frames": frames,
            "needed": needed,
            "margin": margin,
        })

    print(f"\n{split}")

    for key in ["all"] + sorted(
        k for k in stats if k != "all"
    ):
        st = stats[key]

        print(
            f"{key:>4}: "
            f"{st['n']:>6} recordings | "
            f"invalid {st['invalid']:>3} | "
            f"smallest margin {st['min_margin']:>5}"
        )


# 3. Save the inspection results

with open(
    OUT_FILE, "w", encoding="utf-8", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(all_rows[0])
    )

    writer.writeheader()
    writer.writerows(all_rows)


# 4. Display invalid recordings

invalid = [
    r for r in all_rows if r["margin"] < 0
]

print(f"\nInvalid recordings: {len(invalid)}")

for r in invalid:
    print(
        f"{r['split']:>5} | "
        f"id {r['id']:>4} | "
        f"{r['dialect']} | "
        f"frames {r['frames']} < needed {r['needed']}"
    )

print(f"\nResults saved in {OUT_FILE}")