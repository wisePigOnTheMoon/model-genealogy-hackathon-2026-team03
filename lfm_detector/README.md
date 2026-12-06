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

| Path | Contents |
|---|---|
| `pipeline/extract_students.py` | Raw student outputs → `students_text.jsonl` (classifier input) |
| `pipeline/data.py` | Loaders, chat-format thinking/answer splitting, teacher data (`teach.jsonl`) |
| `pipeline/archmap.py` | Architecture of each student from its own `config.json` → `data/arch.json` |
| `pipeline/count_mentions.py` | Identity-probe mention counts (Inkling, Mistral) |
| `pipeline/thinking_rates.py` | Share of each student's responses without a thinking channel → `data/no_thinking.json` |
| `classifier/train_lfm.py`, `classifier/train_loso.py` | LFM3-1.7B classifier and leave-one-student-out training |
| `classifier/run_loso.sh`, `classifier/q_worker.sh` | Multi-GPU fold runners |
| `predictions/loso/` | Per-response classifier outputs, public students (cross-validation) |
| `predictions/loso_all.jsonl` | Per-response classifier outputs, private students |
| `combine/build_submission.py` | Rules and combination; reproduces C9 exactly |
| `combine/dryrun.py`, `combine/submit.py` | Server dry run and official submission |
| `submissions/` | C8 and C9 predictions and server responses |
| `data/` | Public answer keys, student manifest, architectures, identity and thinking signals |
| `experiments/` | Approaches that didn't help |

Large inputs are not in the repo: raw student outputs, teacher responses, `students_text.jsonl` (54 MB) and `teach.jsonl` (34 MB).

## Reproduce

Rebuild C9 from the stored classifier outputs and signals:

```bash
python combine/build_submission.py --out submissions/C9_rebuilt.json
```

Optionally score the public students with a free server dry run. This needs the team API key in `.team_api_key` at the repo root, which is git-ignored:

```bash
python combine/build_submission.py --dry-run
```

Retrain the classifier on a GPU node. Each fold needs about 49 GB of GPU memory:

```bash
python pipeline/extract_students.py
bash classifier/run_loso.sh
python classifier/train_loso.py --holdout all
```

`data/inkling_mentions.json` holds the counts used for submission, computed over 8 identity questions. `data/mentions_recount.json` is the same signal recounted over every probe answer. The counts differ, but each student falls on the same side of zero, and the rule only checks for zero.
