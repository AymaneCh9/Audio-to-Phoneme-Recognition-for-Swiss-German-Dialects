"""Read-only check: do padded frames add symbols
to a prediction?
This script runs the baseline model on the shortest and longest validation recordings, first alone, then in a batch with padding.
It's an experiment to check that the model does not produce symbols for the padded frames, which are not part of the real audio.
Run from the project root:
python -m src.inspect_padding
"""

from pathlib import Path

import soundfile as sf
import torch
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

from src.audio import SAMPLE_RATE, load_audio
from src.dataset import read_manifest

ROOT = Path(__file__).resolve().parents[1]

BASELINE = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"

# Load the pretrained baseline
processor = Wav2Vec2Processor.from_pretrained(BASELINE)
model = Wav2Vec2ForCTC.from_pretrained(BASELINE).eval()

# Find the shortest and longest validation recordings
rows = read_manifest(
    ROOT / "data/processed/manifest_val.csv"
)

rows.sort(
    key=lambda r: sf.info(ROOT / r["audio_path"]).frames
)

short = load_audio(rows[0]["audio_path"])
long = load_audio(rows[-1]["audio_path"])

print(
    f"Short: {len(short) / SAMPLE_RATE:.1f} s | "
    f"Long: {len(long) / SAMPLE_RATE:.1f} s"
)

with torch.no_grad():

    # Experiment A: short audio alone
    alone = processor(
        short,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
    )

    ids_alone = model(**alone).logits.argmax(-1)[0]

    # Experiment B: short audio padded in a batch
    batch = processor(
        [short, long],
        sampling_rate=SAMPLE_RATE,
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    )

    ids_padded = model(**batch).logits.argmax(-1)[0]

# Calculate the real number of frames
n_frames = model._get_feat_extract_output_lengths(
    torch.tensor(len(short))
).item()

print(
    f"Real frames: computed {n_frames} | "
    f"produced alone {len(ids_alone)} | "
    f"padded {len(ids_padded)}"
)

assert n_frames == len(ids_alone), (
    "The frame-count function disagrees with the model"
)

# Decode the predictions
def decode(ids):
    return "".join(processor.batch_decode([ids])[0].split())

print("Alone:             ", decode(ids_alone))
print("Padded, all frames:", decode(ids_padded))
print("Padded, cut:       ", decode(ids_padded[:n_frames]))