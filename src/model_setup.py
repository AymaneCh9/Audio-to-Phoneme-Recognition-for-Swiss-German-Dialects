"""Build the model of a training run: starting weights, new last layer, frozen CNN."""
import json
import sys
from pathlib import Path

import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from src.labels import load_vocab

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
BASELINE_VOCAB_FILE = ROOT / "data/vocab/baseline_vocab.json"
HEAD_INITS = ("random", "copy_baseline")


def copy_baseline_rows(model: Wav2Vec2ForCTC, vocab: dict[str, int]) -> int:
    """Copy the baseline's last-layer rows for every entry shared with our vocabulary.
    Returns the number of copied rows."""
    with open(BASELINE_VOCAB_FILE, encoding="utf-8") as f:
        baseline_vocab = json.load(f)
    baseline = Wav2Vec2ForCTC.from_pretrained(BASELINE)  # loaded with its own last layer

    shared = [s for s in vocab if s in baseline_vocab]
    with torch.no_grad():
        for symbol in shared:
            model.lm_head.weight[vocab[symbol]] = baseline.lm_head.weight[baseline_vocab[symbol]]
            model.lm_head.bias[vocab[symbol]] = baseline.lm_head.bias[baseline_vocab[symbol]]

    for symbol in shared:
        if not torch.equal(model.lm_head.weight[vocab[symbol]],
                           baseline.lm_head.weight[baseline_vocab[symbol]]):
            raise RuntimeError(f"Row of {symbol!r} was not copied correctly")

    del baseline
    return len(shared)


def build_model(base_model: str, head_init: str, vocab: dict[str, int]):
    """Return (model, feature_extractor) for one training run.
    
    base_model: Hugging Face name of the starting weights.
    head_init:  "random" (new last layer) or "copy_baseline" (shared rows copied from the baseline).
    """
    
    if head_init not in HEAD_INITS:
        raise ValueError(f"head_init must be one of {HEAD_INITS}, got {head_init!r}")
    if head_init == "copy_baseline" and base_model != BASELINE:
        raise ValueError("Rows can only be copied when starting from the baseline")

    model = Wav2Vec2ForCTC.from_pretrained(
        base_model,
        vocab_size=len(vocab),
        pad_token_id=vocab["<pad>"],     # the CTC blank
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,
        ignore_mismatched_sizes=True,    # a saved last layer of another size is not loaded
    )

    if head_init == "copy_baseline":
        copied = copy_baseline_rows(model, vocab)
        print(f"Copied {copied} of {len(vocab)} rows from the baseline's last layer")

    model.freeze_feature_encoder()
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(base_model)

    if model.lm_head.in_features != model.config.hidden_size:
        raise RuntimeError("The last layer does not read the transformer's output size")
    if model.lm_head.out_features != len(vocab):
        raise RuntimeError("The last layer does not have one output per vocabulary entry")
    if any(p.requires_grad for p in model.wav2vec2.feature_extractor.parameters()):
        raise RuntimeError("The CNN feature encoder is not frozen")

    return model, feature_extractor


if __name__ == "__main__":
    # Test one setup at a time: python -m src.model_setup exp2a | exp2b | exp3
    setups = {
        "exp2a": (BASELINE, "random"),
        "exp2b": (BASELINE, "copy_baseline"),
        "exp3": ("facebook/wav2vec2-large-xlsr-53", "random"),
    }
    name = sys.argv[1]
    vocab = load_vocab()
    model, feature_extractor = build_model(*setups[name], vocab)

    # Expected values for today's setup
    assert len(vocab) == 40, "Expected the 40-entry training vocabulary"
    assert model.lm_head.in_features == 1024, "Expected 1,024 numbers per frame"

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(model.lm_head)
    print(f"Parameters: {total:,} total | {trainable:,} trainable")

    # One forward pass on 1 second of silence: one score per vocabulary entry, per frame
    with torch.no_grad():
        logits = model(torch.zeros(1, 16_000)).logits
    print(f"Output shape: {tuple(logits.shape)}  (recordings, frames, outputs)")
    assert logits.shape[-1] == len(vocab)
    print(f"{name}: all model checks passed")