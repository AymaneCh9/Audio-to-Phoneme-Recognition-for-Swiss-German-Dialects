# Automatic Phoneme Recognition across Swiss German Dialects: Transfer Learning and Vocabulary Alignment

EPFL CS-433 Machine Learning, Project 2 (Machine Learning for Science, with ZHAW), Fall 2026
Salma Rais · Aymane Chokri · Houda Hafidi Alaoui

This repository contains the code of our project: transcribing Swiss German speech into IPA (International Phonetic
Alphabet) symbols for eight dialects of the [SwissDial](https://mtc.ethz.ch/publications/open-source/swiss-dial.html)
corpus. We compare an unadapted multilingual phoneme recognizer with three fine-tuned wav2vec 2.0 / CTC models that
share one 40-class target vocabulary and an identical training budget. All methods, design choices and results are
described in the report (`report/`).

## Main results

Test set: 1,840 recordings (230 sentences × 8 dialects), 95,533 reference characters.
PER = (substitutions + deletions + insertions) / number of reference characters, with spaces removed and each Unicode
character counted as one unit.

| Model | Starting checkpoint | Output head | Test PER (%) |
|---|---|---|---:|
| Baseline (no training) | `facebook/wav2vec2-xlsr-53-espeak-cv-ft` | Original, 392 classes | 50.44 |
| Exp2a | same, phoneme-supervised | New random head, 40 classes | 5.12 |
| Exp2b | same, phoneme-supervised | 40 classes, 36 shared rows copied from the baseline | **4.99** |
| Exp3 | `facebook/wav2vec2-large-xlsr-53` (self-supervised only) | New random head, 40 classes | 5.03 |

The three adapted models differ by at most 0.13 percentage points; with a single seed we do not claim a significant
ranking between them. Per-dialect and per-topic results are in `results/test_metrics_all_models.csv` and in the report.

## Trained models

The three fine-tuned checkpoints (weights, vocabulary and preprocessing configuration) are on Hugging Face:

| Experiment | Checkpoint |
|---|---|
| Exp2a: phoneme-pretrained model, random head | https://huggingface.co/AymaneHF/swissdial-exp2a_baseline_random_head |
| Exp2b: phoneme-pretrained model, copied head rows | https://huggingface.co/AymaneHF/swissdial-exp2b_baseline_copied_head |
| Exp3: self-supervised XLSR-53 adapted to phonemes | https://huggingface.co/AymaneHF/swissdial-exp3_xlsr53 |

They can be loaded without retraining:

```python
from src.evaluate import load_model
model, feature_extractor, vocab = load_model("AymaneHF/swissdial-exp3_xlsr53", device="cuda")
```

The checkpoints do not give access to the data (see below).

## Data access (not included in this repository)

The SwissDial audio and the phonetic labels are subject to access restrictions set by the project: **they must not be
committed to this repository in any form, nor shared outside the project group without prior authorization from our
supervisor, Melvin Steiger ([stgv@zhaw.ch](mailto:stgv@zhaw.ch))**. Anyone who needs these materials must obtain his
explicit approval. During the project, the data were stored in a private, access-restricted Google Drive. The
`.gitignore` excludes every data folder.

Once access is granted, place the files as follows (paths relative to the repository root):

```
data/raw/labels/filtered_ch_de_transcribed_phonetic_v1.json   # phonetic labels (course SWITCHdrive)
data/raw/audio/<dialect>/ch_<dialect>_<id>.wav                # SwissDial audio, dialects ag be bs gr lu sg vs zh
data/splits/test_ids_fixed.txt                                # official test sentence IDs (included)
```

## Installation

Python 3.10 or later. A GPU is needed for training (we used NVIDIA T4 16 GB and A100 GPUs on Google Colab).

```bash
git clone https://github.com/AymaneCh9/Audio-to-Phoneme-Recognition-for-Swiss-German-Dialects.git
cd Audio-to-Phoneme-Recognition-for-Swiss-German-Dialects
pip install -r requirements.txt
```

Training logs to [Weights & Biases](https://wandb.ai/) (project `swissdial-phonemes`); run `wandb login` first, or set
`use_wandb: false` in the config files.

## Reproducing the results

Run every command **from the repository root**, with `python -m`, so that the `src` modules are found.

### 1. Prepare the data (once)

```bash
python -m scripts.convert_audio     # 22,050 Hz -> 16 kHz mono PCM_16 (polyphase resampling, ratio 320/441)
python -m scripts.build_manifests   # train / validation / test manifests (CSV, one row per recording)
python -m scripts.build_vocab       # 40-class vocabulary from the training labels only
```

- `convert_audio` writes `data/processed/audio_16k/`; the raw files are never modified.
- `build_manifests` keeps all eight recordings of a sentence in the same split. The test split is the official one
  (`data/splits/test_ids_fixed.txt`); the validation split takes 10% of the remaining sentences per topic (seed 2026).
  Result: 2,070 / 229 / 230 sentences, i.e. 16,560 / 1,832 / 1,840 recordings.
- `build_vocab` writes `data/vocab/train_vocab.json` (`<pad>` = CTC blank = 0, `<unk>` = 1, then 38 IPA characters) and
  checks that every validation character is covered.

Optional read-only checks: `scripts.inspect_data` (label file and test IDs), `scripts.inspect_audio_values` (storage
formats and amplitude range), `scripts.inspect_labels` (character inventory), `scripts.inspect_ctc` (every recording has
enough frames for its CTC target). `scripts.inspect_padding` loads the baseline processor, which requires espeak to be
installed.

### 2. Check the pipeline (a few minutes, CPU possible)

```bash
python -m src.metrics          # PER test cases
python -m src.labels           # encoding / CTC decoding tests
python -m src.dataset          # one example and one padded batch
python -m src.model_setup exp2b
python -m src.train configs/smoke_test.yaml   # 16 training / 8 validation recordings, 1 epoch
```

### 3. Train the three models

```bash
python -m src.train configs/exp2a_baseline_random_head.yaml
python -m src.train configs/exp2b_baseline_copied_head.yaml
python -m src.train configs/exp3_xlsr53.yaml
```

Shared settings (identical for the three runs): 10 epochs = 10,350 updates, AdamW with peak learning rate 1e-4,
500 warmup steps then linear decay, batch 8 × gradient accumulation 2, fp16, seed 2026, frozen convolutional feature
encoder, CTC loss averaged over the batch with infinite losses set to zero. Validation PER is computed after each epoch,
and the checkpoint with the lowest validation PER is kept. One run takes about 3 hours on a T4 and under 1 hour on an A100.

Each run writes to `models/<run_name>/`: `checkpoint-*` (the last two epochs) and `best/` (model, feature extractor,
`vocab.json` and a copy of the config). If a run is interrupted, relaunching the same command resumes from the last
checkpoint; to continue the same W&B run, set `WANDB_RUN_ID=<run id>` and `WANDB_RESUME=allow` beforehand.

### 4. Evaluate the four models on the test set

Open `notebooks/evaluate_models.ipynb` (written for Google Colab). It runs the baseline and the three Hugging Face
checkpoints on the test set and produces the overall, per-dialect and per-topic PER, the substitution / deletion /
insertion breakdown and the comparison charts. The notebook expects the Colab secrets `GITHUB_TOKEN` and `HF_TOKEN`, and
the prepared data (`data/processed`) as a zip file on a private Google Drive.

All the evaluation logic lives in `src/evaluate.py`, which reuses the training modules so that every model is decoded
and scored identically. Quick check on 8 test recordings with the baseline: `python -m src.evaluate`.

## Repository structure

```
Audio-to-Phoneme-Recognition-for-Swiss-German-Dialects/
├── configs/                         # One YAML file per training run
│   ├── exp2a_baseline_random_head.yaml
│   ├── exp2b_baseline_copied_head.yaml
│   ├── exp3_xlsr53.yaml
│   └── smoke_test.yaml
├── data/
│   ├── raw/                         # Restricted data, kept out of git (placeholders only)
│   │   ├── audio/
│   │   └── labels/
│   ├── processed/                   # Resampled audio and manifests, kept out of git
│   ├── splits/
│   │   └── test_ids_fixed.txt       # Official test sentence IDs
│   └── vocab/
│       ├── train_vocab.json         # Our 40-class vocabulary
│       └── baseline_vocab.json      # The baseline's 392 entries
├── notebooks/
│   ├── baseline.ipynb               # First baseline evaluation (preliminary, superseded)
│   └── evaluate_models.ipynb        # Final evaluation of the four models
├── report/                          # Final report (PDF)
├── results/
│   ├── test_metrics_all_models.csv  # Final test metrics, all models (overall / dialect / topic)
│   └── baseline_metrics.csv         # Preliminary baseline result (53.24%, older segmentation; superseded)
├── scripts/                         # Data preparation and read-only inspection
│   ├── convert_audio.py
│   ├── build_manifests.py
│   ├── build_vocab.py
│   ├── inspect_data.py
│   ├── inspect_audio_values.py
│   ├── inspect_labels.py
│   ├── inspect_ctc.py
│   └── inspect_padding.py
├── src/
│   ├── audio.py                     # Load a 16 kHz recording listed in a manifest
│   ├── labels.py                    # Vocabulary, label encoding and CTC greedy decoding
│   ├── metrics.py                   # PER (one Unicode character = one unit, spaces removed), with jiwer
│   ├── dataset.py                   # Dataset (normalized audio + label IDs) and CTC batch collator
│   ├── model_setup.py               # Starting checkpoint, new 1024 -> 40 head (random or copied rows), frozen CNN
│   ├── train.py                     # Training with the Hugging Face Trainer, validation PER, best checkpoint
│   └── evaluate.py                  # Test-set predictions and PER tables for any checkpoint
├── requirements.txt
└── README.md
```

## Notes and limitations

- The labels are generated automatically from text (silver standard): a low PER means agreement with these labels,
  not verified phonetic accuracy.
- Each dialect is recorded by a single speaker, so dialect and speaker effects cannot be separated; results measure
  generalization to unseen sentences of the recorded speakers, not to new speakers.
- The baseline writes in another transcription convention; part of the gap to the adapted models reflects this
  convention, not only better recognition.
- The symbol `ɛ` is not in the training-derived vocabulary and is encoded as `<unk>`.
- One seed per configuration: differences between the adapted models are not statistically established.

See the report for the full discussion, the ethical risk assessment and the AI usage statement.

## References

- P. Dogan-Schönberger, J. Mäder, T. Hofmann. *SwissDial: Parallel Multidialectal Corpus of Spoken Swiss German*, 2021. [arXiv:2103.11401](https://arxiv.org/abs/2103.11401)
- A. Baevski et al. *wav2vec 2.0*, NeurIPS 2020. [arXiv:2006.11477](https://arxiv.org/abs/2006.11477)
- A. Conneau et al. *Unsupervised Cross-Lingual Representation Learning for Speech Recognition* (XLSR-53), Interspeech 2021. [arXiv:2006.13979](https://arxiv.org/abs/2006.13979)
- A. Graves et al. *Connectionist Temporal Classification*, ICML 2006.
- Baseline model: [facebook/wav2vec2-xlsr-53-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft)
- Software: PyTorch, Hugging Face Transformers, SciPy, jiwer, Weights & Biases.
