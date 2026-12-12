"""Train one model (exp2a, exp2b or exp3) from its settings file, with W&B graphs.

Run from the project root:  python -m src.train configs/<file>.yaml
"""
import os
import shutil
import sys
import wandb
from pathlib import Path

import torch
import yaml
from transformers import Trainer, TrainingArguments, set_seed

from src.dataset import CTCCollator, SpeechDataset
from src.labels import UNK_CHAR, VOCAB_FILE, LabelCodec, load_vocab
from src.metrics import compute_per
from src.model_setup import build_model
from src.audio import load_audio

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data/processed"
WANDB_PROJECT = "swissdial-phonemes"


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(config_path: Path) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])  # before building the model: the random last-layer rows depend on it

    # --- Model and data ---
    vocab = load_vocab()
    codec = LabelCodec(vocab)
    model, feature_extractor = build_model(cfg["base_model"], cfg["head_init"], vocab)

    train_set = SpeechDataset(MANIFESTS / "manifest_train.csv", feature_extractor, codec)
    val_set = SpeechDataset(MANIFESTS / "manifest_val.csv", feature_extractor, codec)
    if cfg["max_train_samples"]:
        train_set.rows = train_set.rows[: cfg["max_train_samples"]]
    if cfg["max_eval_samples"]:
        val_set.rows = val_set.rows[: cfg["max_eval_samples"]]
    references = [row["phonetic"] for row in val_set.rows]  # raw validation labels, in order
    # Real number of frames of each validation recording: frames made from padding are never decoded 
    val_samples = [len(load_audio(row["audio_path"])) for row in val_set.rows] 
    val_frames = model._get_feat_extract_output_lengths(torch.tensor(val_samples)).tolist()
    
    # --- Validation PER, computed after each epoch ---
    def keep_best_ids(logits, labels):
        """Keep only the best output per frame, to save memory during validation."""
        return logits.argmax(dim=-1)

    def compute_metrics(eval_pred) -> dict:
        if len(eval_pred.predictions) != len(val_frames):
            raise RuntimeError( "Predictions and validation recordings do not match")
        predictions = []
        for frame_ids, n_frames in zip(eval_pred.predictions, val_frames):
            if n_frames > len(frame_ids): 
                raise RuntimeError("Fewer predicted frames than real frames") 
            real = frame_ids[:n_frames]  # drop the frames produced by the padding 
            ids = [codec.blank_id if i == -100 else int(i) for i in real] 
            predictions.append(codec.decode(ids))
        return {
            "per": compute_per(references, predictions)["PER"], 
            "unk_predicted": sum(p.count(UNK_CHAR) for p in predictions),
        }


    # --- Training settings ---
    output_dir = ROOT / "models" / cfg["run_name"]
    os.environ["WANDB_PROJECT"] = WANDB_PROJECT
    os.environ["WANDB_LOG_MODEL"] = "false"  # never upload model files to W&B

    args = TrainingArguments(
        output_dir=str(output_dir),
        run_name=cfg["run_name"],
        report_to=["wandb"] if cfg["use_wandb"] else [],
        num_train_epochs=cfg["num_train_epochs"],
        learning_rate=cfg["learning_rate"],
        warmup_steps=cfg["warmup_steps"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        logging_steps=cfg["logging_steps"],
        fp16=cfg["fp16"] and torch.cuda.is_available(),
        seed=cfg["seed"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="per",
        greater_is_better=False,
        save_total_limit=2,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=CTCCollator(feature_extractor),
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=keep_best_ids,
    )
    has_checkpoint = any(output_dir.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if has_checkpoint else None)

    # --- Save everything evaluate.py will need, in one folder ---
    best_dir = output_dir / "best"
    trainer.save_model(str(best_dir))
    feature_extractor.save_pretrained(str(best_dir))
    shutil.copy(VOCAB_FILE, best_dir / "vocab.json")
    shutil.copy(config_path, best_dir / "config.yaml")
    print(f"Best model saved in {best_dir}")
    
    if cfg["use_wandb"]:
        wandb.finish()


if __name__ == "__main__":
    main(Path(sys.argv[1]))