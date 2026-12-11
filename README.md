# SwissDial — Vocabulary design and phoneme recognition

## Research notes and proposed improvements

These notes summarize our discussions on the current audio-to-phoneme pipeline, vocabulary construction, pretrained weight transfer, composite IPA tokens and unseen phones. Proposed modifications are research hypotheses, not implemented or validated results.

## 1. Current pipeline

The task is to transcribe Swiss German speech into IPA using a Wav2Vec2 model with a CTC output head. The dataset contains audio recordings and IPA reference transcriptions for eight Swiss German dialects.

The audio is resampled to 16 kHz, normalized, processed by the convolutional feature encoder, and then by the contextual Transformer. For each output frame, the Transformer produces a vector $h_t\in\mathbb{R}^{1024}$. The CTC head computes:

$$z_t=Wh_t+b,\qquad p_t=\operatorname{softmax}(z_t).$$

For vocabulary size $K$, $W\in\mathbb{R}^{K\times1024}$ and $b\in\mathbb{R}^{K}$. Each row corresponds to one output token, not necessarily one physical sound. The same matrix is used for every frame. Contextual features can encode information from other frames, such as duration or aspiration.

CTC training sums the probabilities of valid alignments between the audio frames and the target sequence. Greedy inference selects the most probable token at each frame, collapses consecutive identical predictions and removes CTC blanks. Repeated tokens separated by a blank remain distinct.

Example: `[k, k, blank, ʰ, ʰ, a, a]` decodes to `[k, ʰ, a]`, yielding `kʰa`.

### Training and evaluation

- Training: minimize CTC loss and update trainable parameters (the current fine-tuning setup freezes the convolutional feature encoder).
- Validation: compute CTC loss and PER after each epoch; do not update weights.
- Checkpoint selection: choose the checkpoint with the lowest validation PER, not necessarily the lowest validation CTC loss.
- Test: evaluate the final selected model only after methodological decisions are fixed.

CTC loss and PER can evolve differently. The former measures probability assigned to valid target alignments; the latter measures edit errors in decoded sequences.

### Existing experimental setup (as previously discussed)

| Experiment | Initialization | Output head |
|---|---|---|
| Exp. 1 | `facebook/wav2vec2-xlsr-53-espeak-cv-ft` | Original pretrained phonetic head; no SwissDial fine-tuning |
| Exp. 2A | Same pretrained phonetic model | New randomly initialized head |
| Exp. 2B | Same pretrained phonetic model | New head with matching pretrained rows copied |
| Exp. 3 | `facebook/wav2vec2-large-xlsr-53` | New head on self-supervised pretrained encoder |

These descriptions summarize the previously discussed implementation; this document does not report newly verified training results.

## 2. How the current vocabulary is constructed

The current `build_vocab.py` reads `data/processed/manifest_train.csv` and counts the Unicode characters in the `phonetic` column:

```python
counts = Counter()
with open(TRAIN_MANIFEST, encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        counts.update(row["phonetic"])

symbols = sorted(ch for ch in counts if ch != " ")
special = ["<pad>", "<unk>"]
vocab = {token: i for i, token in enumerate(special + symbols)}
```

The resulting dictionary is saved as `data/vocab/train_vocab.json`. It uses only training labels, not audio, validation labels or test labels. Every observed character receives an ID regardless of its frequency. The script excludes literal spaces (not every possible whitespace character).

Example training labels: `demet`, `aːb`, `tʃaː`, `bat`.

| Character | Count |
|---|---:|
| a | 3 |
| t | 3 |
| e | 2 |
| b | 2 |
| ː | 2 |
| d | 1 |
| m | 1 |
| ʃ | 1 |

There are 15 characters and 8 distinct characters. After sorting and adding special entries, the vocabulary is:

```json
{"<pad>": 0, "<unk>": 1, "a": 2, "b": 3, "d": 4,
 "e": 5, "m": 6, "t": 7, "ʃ": 8, "ː": 9}
```

The illustrative head has shape $10\times1024$. In the current project setup discussed previously, the training vocabulary has 38 IPA characters and two special entries, giving a $40\times1024$ head. This size should be rechecked if the training manifest changes.

The original baseline has a much larger vocabulary that includes multi-character tokens. Its exact size and token IDs should be taken from the loaded tokenizer and verified against the original head, rather than hard-coded from earlier counts.

## 3. Phone, phoneme, Unicode character and token

- **Phone:** a speech sound considered in terms of its concrete phonetic realization, conventionally written in square brackets, e.g. `[kʰ]`.
- **Phoneme:** a contrastive sound category in a particular language, conventionally written between slashes. Two phones may be allophones of the same phoneme in one language but contrast in another.
- **Unicode character:** a code point used to write IPA, e.g. `k` or `ʰ`.
- **Token:** a computational output unit chosen by our tokenizer; it can contain one or several Unicode characters.

| IPA representation | Character tokenizer | Composite tokenizer |
|---|---|---|
| k | `[k]` | `[k]` |
| kʰ | `[k, ʰ]` | `[kʰ]` |
| iː | `[i, ː]` | `[iː]` |
| nː | `[n, ː]` | `[nː]` |
| tʃ | `[t, ʃ]` | `[tʃ]` if treated as an affricate |

A phone need not have its own output row to be representable. Conversely, not every arbitrary character combination corresponds to one valid phone. Affricates, diphthongs and length contrasts may require language-specific segmentation conventions.

## 4. Can a model predict a composite sound using separate tokens?

Yes. A CTC output frame does not have to correspond to an independent physical sound. The model can emit `k` and `ʰ` at different frames and decode them into `kʰ`. The Transformer can encode acoustic evidence of aspiration in its contextual representations. Likewise `ː` can be emitted based on evidence of duration, although it is not an independent sound.

Illustrative greedy alignments:

| Target | Possible frame predictions | Decoded tokens |
|---|---|---|
| a | a, a, blank | a |
| aː | a, a, a, ː, blank | a, ː |
| kʰ | k, k, ʰ, blank | k, ʰ |

These alignments are examples, not observed model outputs. CTC does not prescribe the exact frame where a modifier must be emitted.

### Benefits and limitations

Character-level tokenization uses a small vocabulary and permits compositional generalization to combinations not observed in training, provided all required characters exist. The modifier `ʰ`, for example, can share information across several aspirated consonants.

However, it requires multiple emissions for some single phones and can generate linguistically invalid combinations, such as isolated modifiers. A completely missing character cannot be generated by ordinary concatenation unless an equivalent encoding is explicitly defined.

## 5. Shared weights and possible gradient interference

Consider two targets, `ka` and `kʰa`. Under character tokenization, both contain `k` and both influence the same classifier row $w_k$.

For an illustrative two-example loss:

$$L=\tfrac12(L_{ka}+L_{kʰa}),$$

$$\nabla_{w_k}L=\tfrac12(\nabla_{w_k}L_{ka}+\nabla_{w_k}L_{kʰa}).$$

These gradients may reinforce common acoustic characteristics or interfere with each other. This motivates the hypothesis that separating `k` and `kʰ` into dedicated classes could improve specialization. It is not evidence that interference actually occurs or that composite tokens will perform better.

The model can already distinguish different contextual vectors $h_t$ using the same classifier row. Composite tokens also share the Transformer, and their logits interact through softmax. Thus separate rows do not make their learning independent. All output rows can receive gradients, including rows not present as positive targets.

| Character tokens | Composite tokens |
|---|---|
| Smaller head | Larger head |
| Direct sharing across modifiers | Dedicated output weights for selected phones |
| Flexible composition | More restrictive if standalone modifiers are removed |
| Multiple emissions for certain phones | Fewer emissions for grouped units |
| May discard pretrained composite rows | Can reuse matching pretrained composite rows |
| More observations per shared unit | Rare composite classes may have limited training evidence |

## 6. Detecting composites in SwissDial transcriptions

Example fragments from the supplied eight-dialect sample (sentence ID 0):

| Fragment | Candidate composite | Possible interpretation |
|---|---|---|
| `tsiːt` | `ts`, `iː` | Affricate candidate and long vowel |
| `kɑnː` | `nː` | Long consonant |
| `ɡseː` | `eː` | Long vowel |
| `sɪəɡerfelm` | `ɪə` | Diphthong candidate |
| `sɪəɡerfɪum` | `ɪu` | Diphthong candidate |

The sample demonstrates notation, not training-set membership or corpus-wide frequency. A substring match cannot establish phonetic boundaries. For example, `rf` occurs in `sɪəɡerfelm`, but should not automatically become a phonetic token.

### Candidate detection strategies

1. Group IPA base symbols with explicit modifiers, such as length `ː`, aspiration `ʰ` and combining nasalization marks.
2. Use the original baseline vocabulary as an external candidate list for multi-character tokens, excluding special/control tokens.
3. Validate affricates and diphthongs against the Swiss German transcription convention or an independent linguistic inventory.
4. Count actual segmented occurrences in the training set. Optionally choose a minimum frequency on validation data to avoid very sparse classes.

Apply a documented Unicode normalization policy consistently to both vocabularies and labels. For example, nasalized vowels may have composed or decomposed Unicode encodings. Do not assume visually identical strings have identical code points. Keep word boundaries during segmentation to avoid accidentally merging characters from different words.

### Illustrative longest-match tokenizer

```python
import re
from collections import Counter

# Illustrative candidates only; not a validated SwissDial inventory.
composites = ["iː", "eː", "nː", "ts", "ɪə", "ɪu"]
pattern = "|".join(re.escape(t) for t in
                   sorted(composites, key=len, reverse=True))

def tokenize(text):
    return re.findall(pattern + r"|\S", text)

print(tokenize("tsur tsiːt kɑnː ts ɡseː"))
# ['ts', 'u', 'r', 'ts', 'iː', 't', 'k', 'ɑ', 'nː',
#  'ts', 'ɡ', 's', 'eː']
```

Replace `counts.update(row["phonetic"])` by `counts.update(tokenize(row["phonetic"]))` when constructing an observed composite vocabulary. This alone is not sufficient: the label encoder must use exactly the same tokenizer, and decoding must concatenate tokens correctly. Longest-match is a deterministic heuristic, not a phonetic parser.

## 7. Transfer of pretrained output weights

Experiment 2B copies the weight and bias of tokens that match exactly between the original and new vocabularies. If token IDs differ, use each vocabulary's own ID:

$$W_{new}[id_{new}(s),:]=W_{old}[id_{old}(s),:]$$

$$b_{new}[id_{new}(s)]=b_{old}[id_{old}(s)].$$

With character-only labels, the pretrained row for `iː` cannot be copied to a dedicated `iː` class, because that class does not exist. The rows for `i` and `ː` are not equivalent to the original `iː` row; one cannot simply add or average classifier weights and assume an equivalent CTC model.

Using selected composite tokens can preserve more relevant pretrained rows. `ignore_mismatched_sizes=True` does not automatically preserve a subset of a resized head: explicitly copy matching rows from the original model. Special tokens must be matched by function (in particular CTC blank), not blindly by name or numerical ID.

## 8. Unseen phones and vocabulary coverage

The current training-only vocabulary is defined as:

$$V_{train}=\bigcup_{i\in Train}\operatorname{characters}(y_i).$$

There is no guarantee that every evaluation transcription is representable by this vocabulary. In our discussion, an absent character was identified by inspecting evaluation labels. This is a methodological warning, not a reason to add that specific character to the model.

Three distinct goals must be separated:

- **Representability:** can the output vocabulary express a phone's transcription, possibly through several tokens?
- **Recognition:** can the model correctly infer that phone from audio?
- **Coverage:** does the selected inventory include all phones within a defined scope?

A finite alphabet can represent arbitrarily many finite sequences, but cannot guarantee a faithful transcription of every possible human sound or every distinction in continuous speech. For Swiss German, coverage can be defined relative to an independent phonetic inventory and transcription convention. Recognition of unseen phones is never guaranteed merely by adding output rows.

### Avoiding test leakage

Looking at test labels for a post-hoc error analysis is not itself training leakage if the model and evaluation are already frozen. Using those observations to choose the vocabulary, threshold or architecture and reporting the same test set as untouched is test contamination. Since we have already discussed a test-specific observation, record it transparently. Prefer a new untouched holdout for a genuinely independent final evaluation if changes are influenced by that observation; otherwise clearly disclose the limitation and agree on the protocol with the instructor.

Possible independently defined extended vocabulary:

$$V_{extended}=V_{train}\cup V_{external},$$

where $V_{external}$ is the baseline phonetic inventory or an external Swiss German inventory, fixed without inspecting evaluation labels. Harmonize special tokens and tokenization. Even the complete baseline inventory is not a guarantee of universal phone coverage.

### Catastrophic forgetting

Keeping pretrained rows for phones absent from training makes them structurally predictable, but CTC fine-tuning may suppress these classes because they have no positive training targets. Freezing only those rows does not preserve the original encoder representations or the relative competing logits. Possible experiments include freezing more of the encoder, regularization/distillation using the original model, or retaining the original baseline as a separate fallback. These are hypotheses requiring evaluation.

## 9. Unknown token and confidence-based rejection

The current vocabulary contains `<unk>`, but because the vocabulary is constructed from training labels, no ordinary training character should map to it. Consequently the model receives little or no positive supervision for predicting unknown characters. In the previously discussed `labels.py`, `<unk>` is also removed during decoding, so an emitted unknown would disappear from the final transcription.

A proposed alternative is to flag uncertain predictions. For example, after softmax, if the highest confidence is 0.28, a threshold of 0.50 could cause the model to abstain rather than force the top class.

$$\hat y_t=\begin{cases}\arg\max_k p_t(k)&\max_k p_t(k)\ge\tau,\\ \text{unknown}&\text{otherwise.}\end{cases}$$

This equation is an illustrative frame-level rule, not a recommended final CTC decoder. Low-confidence frames can be normal transitions, blanks or ambiguous known phones. Replacing them indiscriminately can create false insertions. Prefer investigating confidence aggregated around decoded nonblank token spans, and preserve blanks and CTC collapse rules. Calibrate the threshold on validation data only; use simulated held-out phones or independently sourced out-of-inventory examples if suitable.

Softmax probabilities are not guaranteed calibrated: a model can confidently misclassify an unseen phone. `<unk>` can signal uncertainty but cannot recover the actual missing IPA character. A fallback to the original baseline might recover a phone it knows, but requires a consistent segmentation and confidence/alignment policy. Keep rejection markers in output if evaluating rejection; do not silently discard them or treat them as a correct transcription of any unknown phone.

## 10. Proposed experimental plan

Keep audio preprocessing, split by sentence ID across dialects, training budget and checkpoint selection consistent wherever possible. Use validation results to choose variants and do not tune on the final test set.

| Proposed variant | Vocabulary and method | Research question |
|---|---|---|
| A | Current character-only vocabulary | Reference condition |
| B | Training-derived base + modifier composites | Does grouping explicit modifiers improve recognition? |
| C | Hybrid vocabulary with validated baseline composite candidates | Does preserving more pretrained rows improve performance? |
| D | Independently defined extended phonetic inventory + training units | Can broader representability be retained after adaptation? |
| E | Selected model + confidence rejection or original baseline fallback | Can uncertainty handling improve reliability or unseen-phone recognition? |

For B/C/D, compare random head vs copied rows if computationally feasible, to separate tokenization effects from weight initialization. For D, explicitly assess the effect of fine-tuning on previously learned but unseen-in-training classes using independent development data. No proposed result is assumed in advance.

### Evaluation and fair comparison

The existing PER implementation compares Unicode characters after whitespace removal, so it is more precisely an IPA character error rate under that convention. Comparing edit distance directly on each model's native token sequence would be unfair because the reference lengths and units differ.

Use a common evaluation representation for all experiments:

$$ER=\frac{\sum_i(S_i+D_i+I_i)}{\sum_i N_i}.$$

Report corpus-level error rates (not a simple mean of per-utterance rates), including a common character-level rate and, if a validated phonetic segmenter is available, a common phone-level rate. Consider PER by dialect, errors on short/long vowels and aspirated/unaspirated consonants, modifier deletions/insertions, confusion patterns, vocabulary size, proportion of reusable head rows, and coverage of independent target inventories. For rejection experiments, additionally report coverage vs error among accepted predictions and detection errors on independently defined unknown examples.

## 11. Implementation checklist

- [ ] Establish independent phonetic inventory and segmentation conventions with the team/instructor.
- [ ] Audit baseline vocabulary, special tokens and exact head dimensions.
- [ ] Count composite candidates from training labels only; record frequencies and matching pretrained IDs.
- [ ] Implement one shared tokenizer for vocabulary construction and label encoding.
- [ ] Test Unicode normalization, spaces, modifiers, overlapping composites and unseen tokens.
- [ ] Verify vocabulary IDs, CTC blank, head shape, copied weights and biases.
- [ ] Adapt decoding so multi-character tokens and unknown markers are handled correctly.
- [ ] Ensure padding frames do not introduce spurious decoded predictions.
- [ ] Implement a common evaluation representation and verify edit-distance aggregation.
- [ ] Run a smoke test before full training.
- [ ] Compare variants on validation, document configuration and random seed.
- [ ] Define a leakage-aware final evaluation protocol before reporting test performance.

## 12. Open questions for the professor

1. Does “every possible phone should be predictable” mean representability in a predefined Swiss German inventory, or accurate recognition of phones unseen in training?
2. Is character-level IPA acceptable if complete phones can be represented as sequences, or should each phone correspond to one output token?
3. Which transcription convention should define diphthongs, affricates, long segments and diacritics?
4. Can we use the original baseline inventory or an independent linguistic inventory to guarantee broader representability without test-dependent vocabulary selection?
5. How should we handle the already observed test-vocabulary discrepancy when reporting final results?

## Main conclusion

Our current character vocabulary is simple and compositional, but it may lose useful pretrained composite classifiers and exclude unseen symbols. A hybrid or independently extended vocabulary is a reasonable research direction, not a guaranteed improvement. We must distinguish representability, acoustic recognition and uncertainty detection, maintain a consistent tokenization and evaluation protocol, and avoid using test information to make model-design decisions.
