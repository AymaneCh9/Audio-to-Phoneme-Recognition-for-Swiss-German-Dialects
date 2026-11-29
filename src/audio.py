"""Load a converted audio file listed in a manifest, ready for the model."""
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16_000


def load_audio(audio_path: str) -> np.ndarray:
    """Read one audio file and return its samples.

    audio_path: path relative to the project root, as stored in the manifest
                (e.g. "data/processed/audio_16k/ag/ch_ag_0009.wav").
    Returns a 1-D float32 array: 16,000 samples per second, values in [-1, 1].
    """
    full_path = ROOT / audio_path
    audio, sr = sf.read(full_path, dtype="float32")
    if sr != SAMPLE_RATE:
        raise ValueError(f"{full_path}: expected {SAMPLE_RATE} Hz, got {sr} Hz")
    if audio.ndim != 1:
        raise ValueError(f"{full_path}: expected mono, got shape {audio.shape}")
    return audio