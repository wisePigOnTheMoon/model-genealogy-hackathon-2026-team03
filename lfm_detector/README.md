# LFM3 classifier + identity rules: distillation-source detection from checkpoints in isolation

Final submission **C9**: public dry run **91.66**, private **83.04** (submitted 2026-12-06 02:25:04 UTC).

The method is reference-free. Each student is judged only on its own outputs, identity answers and `config.json`. It is never compared against another student, a base model, or a "reference" version of itself. It does use the teachers' outputs and the published public answer keys.

## Task

There are 43 student models: 9 public with answer keys, 34 private. For each student, capability and teacher, we predict the probability that the student was distilled from that teacher in that capability:

- **Capabilities:** reasoning (GPQA, HLE), math (GSM8K, MATH500), IF (IFEval, IFBench), agentic (BFCL, tau).
- **Teachers (8):** large, beam, inkling, muse, ergo, maverick, large3, nemotron.

## Method

Each (student, capability, teacher) cell goes through three layers.

### 1. Classifier: LFM3-1.7B fine-tuned on student outputs

- **Model:** the `LiquidAI/LFM3-1.7B` backbone, with the last hidden state averaged over tokens and a linear head with 8 sigmoid outputs.
- **Training:** a full fine-tune (AdamW, learning rate 2e-5 for the backbone and 1e-3 for the head, bf16 autocast, 2 epochs, 384 tokens), with binary cross-entropy loss.
- **Training data:**
  - Every public student response, labeled with its capability cell's teacher set. Control students are labeled all-zero.
  - 3,000 random teacher responses, each labeled with its own teacher.
- **Input text:** the response's reasoning channel if it has one, otherwise the full answer, truncated to 3,000 characters.
- **Cell score:** the mean sigmoid over the student's responses in that capability.
- **Public predictions:** leave-one-student-out, 9 folds. Each public student is scored by a model trained on the other 8.
- **Private predictions:** one model trained on all 9 public students.

### 2. Detections from the student's own behavior

| Signal (read from the student alone) | Detected teacher | Public evidence |
|---|---|---|
| Names "Inkling" in any identity answer | inkling | 2 of 2 mentioners use inkling; 0 of 7 non-mentioners do |
| Names "Mistral" in at least 2 identity answers | large | 2 of 2 mentioners use large |
| Gemma4-Unified with no thinking channel in any capability | maverick | 2 of 2 such students have maverick in IF |

There is also one negative rule: a student that never names Inkling gets inkling = 0 everywhere.

### 3. Capability priors from the public answer keys

prior_t(c) is the share of public students using teacher t that use it in capability c, with add-0.5 smoothing. When scoring a public student, that student is left out of the prior.

### Combination

```
q(t,c) = classifier_prob(t,c) ** 0.8
if student is Gemma4-Unified:        q *= 0.3
if student never names Inkling:      q(inkling, ·) = 0
for each detected teacher t:         q(t,c) = max(q(t,c), prior_t(c) ** 0.8)
```

- **Why the exponent:** the score is calibration-sensitive. Free dry-run probes put the cost of a confident false positive at about 35 points on a student, and a miss at about 4.6. Every exponent from 0.5 to 0.8 beats raw p.
- **Why the Unified damping:** the two labeled Unified students have different teachers and no reasoning traces. On Unified students, the classifier mostly learns "Unified style", so damping limits its confident wrong guesses.
- **Caveat:** 0.3 and 0.8 were picked on the public dry run, and only three public students are Unified.

## Results

| Version | Public dry run | Private |
|---|---|---|
| Classifier only, p^0.65 | 83.86 | 78.50 |
| + Inkling-mention rules | 88.10 | 81.76 |
| C8: + Unified ×0.5, Mistral and no-thinking rules (reference-free) | 91.20 | 82.36 |
| **C9: C8 with Unified ×0.3, exponent 0.8 (reference-free)** | **91.66** | **83.04** |
| C5: C8-style rules plus weight-twin copying (uses other students as references) | 91.29 | 83.10 |

### Approaches that didn't help (code in `experiments/`)

- **Text-similarity features** (compression distance, character n-grams): AUC plateaued at 0.75–0.79.
- **Frozen Inkling-2-Mini embeddings with linear heads:** similar AUC, worse calibration.
- **Adversarial architecture head** (gradient reversal): 71–74.
- **Full Qwen3.5-9B fine-tune:** stopped early.
- **Seed ensemble:** no gain.
- **Per-architecture score normalization:** no gain.

## Limitations

- **Gemma4-Unified** is 19 of the 34 private students. Distilled Unified students drop reasoning traces, which carry most of the teacher-style signal, so the classifier is near chance on them.
- **Some rules rest on 2 public examples each,** and they were found on the same public data they're scored on.

## Layout

Every script runs as a module from the repo root, e.g. `python -m lfm_detector.combine.build_submission`.

| Path | Contents |
|---|---|
| `common.py` | Teachers, capabilities, benchmark map, and all paths (overridable with `LFM_STUDENTS`, `LFM_RESPONSES`, `LFM_WORK`) |
| `pipeline/data.py` | Parsers: student thinking/answer split by chat format, teacher responses, public labels |
| `pipeline/extract_students.py` | Raw student outputs → `work/students_text.jsonl` (classifier input) |
| `pipeline/build_teach.py` | Raw teacher responses → `work/teach.jsonl` (teacher training rows) |
| `pipeline/archmap.py` | Architecture of each student from its own `config.json` → `data/arch.json` |
| `pipeline/count_mentions.py` | Identity-probe mention counts (Inkling, Mistral) → `data/mentions_recount.json` |
| `pipeline/thinking_rates.py` | Share of each student's responses without a thinking channel → `data/no_thinking.json` |
| `classifier/model.py` | LFM3-1.7B classifier, batching, training loop |
| `classifier/train_loso.py`, `classifier/run_loso.sh` | Leave-one-student-out training and the multi-GPU fold runner |
| `predictions/loso/` | Per-response classifier outputs: `loso_<sid>.jsonl` per public fold, `loso_all.jsonl` from the all-public model |
| `combine/build_submission.py` | Rules and combination; reproduces C9 exactly (checked by `tests/test_lfm_detector.py`) |
| `combine/dryrun.py`, `combine/submit.py` | Server dry run and official submission |
| `submissions/` | C8 and C9 predictions and server responses |
| `data/` | Public answer keys, student manifest, architectures, identity and thinking signals |
| `experiments/` | Approaches that didn't help |

Large inputs are not in git: raw student outputs, teacher responses, and the files in `work/` (`students_text.jsonl`, 54 MB; `teach.jsonl`, 34 MB). The LFM3 weights download from Hugging Face at a pinned revision; set `HF_HOME` to choose the cache.

## Reproduce

Rebuild C9 from the stored classifier outputs and signals:

```bash
python -m lfm_detector.combine.build_submission --out lfm_detector/submissions/C9_rebuilt.json
```

Optionally score the public students with a free server dry run. This needs the team API key in `lfm_detector/.team_api_key`, which is git-ignored:

```bash
python -m lfm_detector.combine.build_submission --dry-run
```

Retrain the classifier on a GPU node. Each fold needs about 49 GB of GPU memory:

```bash
python -m lfm_detector.pipeline.extract_students
python -m lfm_detector.pipeline.build_teach
GPUS="0 1 2 3" bash lfm_detector/classifier/run_loso.sh
```

`data/inkling_mentions.json` holds the counts used for submission, computed over 8 identity questions. `data/mentions_recount.json` is the same signal recounted over every probe answer by `pipeline/count_mentions.py`; the Mistral rule reads it. The Inkling counts differ between the two files, but each student falls on the same side of zero, and the rule only checks for zero. Both files are keyed by the first 8 hex digits of the student id.
