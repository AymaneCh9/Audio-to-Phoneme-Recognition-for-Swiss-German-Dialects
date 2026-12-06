# Audio-to-Phoneme Recognition for Swiss German Dialects

**EPFL — CS-433 Machine Learning | Fall 2026 | Project 2**

This project investigates automatic phonetic transcription of Swiss German speech. The objective is to predict International Phonetic Alphabet (IPA) transcriptions directly from audio and compare three wav2vec-based approaches.

## Project status

Last updated: 6 December 2026 by Houda.

-  Inspect and prepare the raw data : OK
-  Resample audio to 16 kHz and build the train/test manifests : OK
-  Inspect the IPA character inventory : OK
-  Generate baseline predictions for the full test set : OK
-  Finalize baseline metrics using the official Unicode-character PER definition : OK
-  Complete the required linguistic data analysis and test-set analysis : NOT YET
-  Fine-tune the baseline model on SwissDial : Preprocessing step is done
-  Adapt and fine-tune a general speech model : NOT YET
-  Compare the three models and complete the report : NOT YET
-  NEW : Vocab has been added by Aymane : Must be reviewed

## Dataset

The project uses a subset of [SwissDial](https://mtc.ethz.ch/publications/open-source/swiss-dial.html), consisting of 2,529 sentences recorded in eight Swiss German dialects (AG, BE, BS, GR, LU, SG, VS and ZH), for a total of 20,232 utterances.

Each utterance has an audio recording and an automatically generated IPA transcription. Written dialect text is used for linguistic analysis only, not for model training. The IPA labels are a silver standard and may contain errors or inconsistencies.

The official test split contains 230 sentence IDs (1,840 utterances). Each test sentence is held out across all eight dialects to prevent sentence-level data leakage.

## Repository structure

```text
.
├── configs/                      # Experiment configurations
├── data/
│   ├── raw/
│   │   ├── audio/                # Original recordings (private)
│   │   └── labels/               # IPA annotations (private)
│   ├── processed/                # 16 kHz audio and CSV manifests (private)
│   └── splits/                   # Fixed test sentence IDs
├── models/
│   ├── baseline/
│   ├── finetuned_xlsr_espeak/
│   └── general_wav2vec/
├── notebooks/
│   └── baseline.ipynb            # Baseline inference and evaluation
├── report/                       # Project report
├── results/
│   ├── figures/                  # Plots and learning curves
│   ├── metrics/                  # Aggregated evaluation metrics
│   └── predictions/              # Utterance-level predictions (private)
├── src/
│   ├── audio.py                  # Audio loading utility
│   ├── inspect_data.py           # Raw data integrity checks
│   ├── inspect_audio_values.py   # Audio format and amplitude inspection
│   ├── convert_audio.py          # Resampling to 16 kHz
│   ├── build_manifests.py        # Train/test manifest generation
│   └── inspect_labels.py         # Unicode character inventory
├── .gitignore
└── README.md
```

Some directories are placeholders for later experiments.

## Getting started

Run the following commands from the repository root in a Python environment:

```bash
pip install numpy scipy soundfile pandas torch transformers jiwer jupyter
```

Obtain the audio, phonetic annotations and fixed test IDs through the official project data sources. Place them in the corresponding local directories before running the preprocessing scripts.

```bash
python src/inspect_data.py
python src/inspect_audio_values.py
python src/convert_audio.py
python src/build_manifests.py
python src/inspect_labels.py
```

The preprocessing steps generate `data/processed/audio_16k/`, `manifest_train.csv` and `manifest_test.csv`. The manifests associate each utterance with its sentence ID, dialect, topic, audio path and reference IPA transcription.

Open `notebooks/baseline.ipynb` in Jupyter or VS Code to run baseline inference and evaluation.

## Models and evaluation

| Experiment | Approach | Status |
|---|---|---|
| Baseline | `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, evaluated without training | Inference completed |
| Fine-tuned baseline | Adapt the baseline model to SwissDial | Planned |
| General speech model | Adapt a wav2vec-based model not previously trained for phoneme recognition | Planned |

The main metric is the Phone Error Rate (PER), defined as the total number of substitutions, deletions and insertions divided by the total number of reference Unicode characters across the evaluated utterances. Whitespace is ignored on both sides, and multi-character phonetic units are not grouped for scoring.

All three models will be evaluated on the same fixed test set. Global PER and PER per dialect will be reported, with a comparable training budget for the two fine-tuned models.

### Results

| Model | Overall PER |
|---|---:|
| Baseline | Final score pending verification |
| Fine-tuned baseline | — |
| General speech model | — |

The baseline notebook saves per-utterance predictions in `results/predictions/baseline_predictions.csv` and aggregated scores in `results/metrics/baseline_metrics.csv`. Per-topic scores are also computed for exploratory analysis.

## Data handling

SwissDial audio and the provided IPA annotations must not be committed to Git or shared outside the project group. This restriction also applies to processed audio, manifests, prediction files containing reference annotations, and notebook outputs displaying reference labels. Keep data and related artifacts private, including on external compute platforms. Clear sensitive notebook outputs before committing and check `.gitignore` and `git status`. Delete the provided IPA labels once the project has been graded.

## Progress log

| Date | Update |
|---|---|
| 2026-12-04 | Data preparation scripts implemented; baseline evaluated on all 1,840 test utterances; official PER convention identified for final metric verification. |

NOTE to be deleted before submission :

This part serves to Update the project status, results table and progress log to keep in track the points we'll need to discuss during the next meeting :
 Check if the seperation token part is ok 
 rerun the notebook as it didn't work for me 
 Start the fine tuning part
 the baseline finetuning requires to solve the following problem : the "y" doesn't exist in the data that helped training the baseline , problem : it is in our data so we need to find a way to make the model able to predict this unicode.
 Next, we need to see if giving the model a smaller vocab would be a good idea to let it "focus" more on the german/Swiss sounds, this seems to be a good idea , but would it cause some overfitting ? Needs to be checked 
