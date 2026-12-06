"""Turn manifest rows into training examples, and examples into padded batches."""

import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import Wav2Vec2FeatureExtractor

from src.audio import load_audio, SAMPLE_RATE
from src.labels import LabelCodec, load_vocab

ROOT = Path(__file__).resolve().parents[1]


def read_manifest(path: Path) -> list[dict]:
    """Read a manifest CSV into a list of rows (one dict per recording)."""
    
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class SpeechDataset(Dataset):
    """Row n of a manifest -> {"input_values": normalized audio, "labels": label numbers}."""

    def __init__(self, manifest_path: Path, feature_extractor, codec: LabelCodec):
        self.rows = read_manifest(manifest_path)
        self.feature_extractor = feature_extractor
        self.codec = codec

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, n: int) -> dict:
        row = self.rows[n]
        audio = load_audio(row["audio_path"])
        input_values = self.feature_extractor(audio, sampling_rate=SAMPLE_RATE).input_values[0]
        labels = self.codec.encode(row["phonetic"])
        return {"input_values": input_values, "labels": labels}


class CTCCollator:
    """Examples of different lengths -> one batch of equal-length tables."""

    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor

    def __call__(self, examples: list[dict]) -> dict:
        
        # Audio: filled with 0 up to the longest one, plus the attention mask
        batch = self.feature_extractor.pad(
            [{"input_values": e["input_values"]} for e in examples],
            padding=True,
            return_tensors="pt",
        )
        
        # Labels: filled with -100, which the CTC loss ignores
        max_len = max(len(e["labels"]) for e in examples)
        labels = torch.full((len(examples), max_len), -100, dtype=torch.long)
        for k, e in enumerate(examples):
            labels[k, : len(e["labels"])] = torch.tensor(e["labels"])
        batch["labels"] = labels
        return batch


if __name__ == "__main__":
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-large-xlsr-53")
    codec = LabelCodec(load_vocab())
    dataset = SpeechDataset(ROOT / "data/processed/manifest_val.csv", feature_extractor, codec)

    # One example
    ex = dataset[0]
    ref = "".join(dataset.rows[0]["phonetic"].split())
    print(f"Examples: {len(dataset)}")
    print(f"Audio: {len(ex['input_values'])} samples | mean {ex['input_values'].mean():.3f} | "
          f"std {ex['input_values'].std():.3f}")
    assert len(ex["labels"]) == len(ref), "One number per label character"

    # One batch of 4
    collator = CTCCollator(feature_extractor)
    batch = collator([dataset[n] for n in range(4)])
    print({k: tuple(v.shape) for k, v in batch.items()})
    for k in range(4):
        n_real = int((batch["labels"][k] != -100).sum())
        assert n_real == len(dataset[k]["labels"]), "Label filling must be -100 only"
        assert int(batch["attention_mask"][k].sum()) == len(dataset[k]["input_values"]), \
            "Attention mask must mark exactly the real audio"
    print("All dataset tests passed")