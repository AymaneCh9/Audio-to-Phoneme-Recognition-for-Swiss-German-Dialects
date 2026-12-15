"""Evaluate one model on the test set: predictions -> PER overall, per dialect, per topic.

Reuses the training pipeline unchanged, so a model is decoded exactly as during validation:
  - src.dataset : SpeechDataset (audio -> normalized input values) and CTCCollator (padding + mask)
  - src.labels  : LabelCodec.decode (CTC rule: merge identical neighbours, remove blanks)
  - src.metrics : compute_per (spaces removed, one Unicode character = one unit)

Works for the baseline and for our 3 trained models: each one is decoded with ITS OWN vocabulary,
read from the model's Hugging Face repository (vocab.json). No espeak is needed.

Quick check from the project root:  python -m src.evaluate
"""
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from src.dataset import CTCCollator, SpeechDataset
from src.labels import LabelCodec
from src.metrics import compute_per

ROOT = Path(__file__).resolve().parents[1]
TEST_MANIFEST = ROOT / "data/processed/manifest_test.csv"
BASELINE_ID = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"


def load_model(model_id: str, token: str | None = None, device: str = "cpu"):
    """Hugging Face repository -> (model, feature extractor, vocabulary {symbol: number})."""
    model = Wav2Vec2ForCTC.from_pretrained(model_id, token=token).to(device).eval()
    # The attention mask tells the model which samples are real audio and which are padding
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        model_id, token=token, return_attention_mask=True
    )
    with open(hf_hub_download(model_id, "vocab.json", token=token), encoding="utf-8") as f:
        vocab = json.load(f)

    # The vocabulary must describe exactly the model's outputs, and <pad> must be the CTC blank
    if len(vocab) != model.config.vocab_size:
        raise RuntimeError(f"{model_id}: {len(vocab)} vocabulary entries, "
                           f"{model.config.vocab_size} model outputs")
    if vocab["<pad>"] != model.config.pad_token_id:
        raise RuntimeError(f"{model_id}: <pad> is not the model's blank")
    return model, feature_extractor, vocab


def skipped_ids(vocab: dict[str, int]) -> set[int]:
    """Special entries that are not sounds (e.g. the baseline's <s> and </s>): treated as blanks.
    <pad> is already the blank, and <unk> is kept on purpose (it counts as an error)."""
    return {i for s, i in vocab.items()
            if s.startswith("<") and s.endswith(">") and s not in ("<pad>", "<unk>")}


def predict(model, feature_extractor, vocab: dict[str, int], manifest_path: Path = TEST_MANIFEST,
            batch_size: int = 8, device: str = "cpu", max_samples: int | None = None):
    """Run the model on every recording of a manifest -> (manifest rows, predicted IPA strings)."""
    codec = LabelCodec(vocab)
    skip = skipped_ids(vocab)
    dataset = SpeechDataset(manifest_path, feature_extractor, codec)
    if max_samples:
        dataset.rows = dataset.rows[:max_samples]
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=CTCCollator(feature_extractor))

    predictions = []
    with torch.no_grad():
        for batch in loader:
            if "attention_mask" not in batch:
                raise RuntimeError("No attention mask: padded audio would change the predictions")
            mask = batch["attention_mask"]
            logits = model(batch["input_values"].to(device), attention_mask=mask.to(device)).logits
            frame_ids = logits.argmax(dim=-1).cpu()
            # Real number of frames of each recording: frames made from padding are never decoded
            n_frames = model._get_feat_extract_output_lengths(mask.sum(dim=1)).tolist()
            for ids, n in zip(frame_ids, n_frames):
                ids = [codec.blank_id if i in skip else i for i in ids[:n].tolist()]
                predictions.append(codec.decode(ids))

    if len(predictions) != len(dataset.rows):
        raise RuntimeError("Predictions and test recordings do not match")
    return dataset.rows, predictions


def per_table(rows: list[dict], predictions: list[str], model_name: str) -> list[dict]:
    """PER overall, per dialect and per topic, in the format of baseline_metrics.csv (+ model)."""
    groups = [("global", "all", list(range(len(rows))))]
    for category, column in (("dialect", "dialect"), ("thema", "thema")):
        for name in sorted({row[column] for row in rows}):
            groups.append((category, name, [k for k, row in enumerate(rows) if row[column] == name]))

    table = []
    for category, name, idx in groups:
        result = compute_per([rows[k]["phonetic"] for k in idx], [predictions[k] for k in idx])
        table.append({"model": model_name, "category": category, "name": name,
                      "n_samples": len(idx), **result})
    return table


def evaluate(model_id: str, model_name: str, token: str | None = None, device: str = "cpu",
             batch_size: int = 8, max_samples: int | None = None) -> list[dict]:
    """Load one model, predict the test set, return its PER table. Frees the GPU afterwards."""
    model, feature_extractor, vocab = load_model(model_id, token=token, device=device)
    rows, predictions = predict(model, feature_extractor, vocab, batch_size=batch_size,
                                device=device, max_samples=max_samples)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return per_table(rows, predictions, model_name)


if __name__ == "__main__":
    # Smoke test on CPU: baseline on the first 8 test recordings
    table = evaluate(BASELINE_ID, "baseline", max_samples=8)
    overall = table[0]
    assert overall["category"] == "global" and overall["n_samples"] == 8
    assert 0 <= overall["PER"], "PER cannot be negative"
    print(f"Baseline PER on 8 test recordings: {overall['PER']:.2%}")
    print("Evaluate smoke test passed")