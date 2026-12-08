# Writeup: a fine-tuned LFM3-1.7B distillation classifier

We fine-tune a small language model to read a student's benchmark responses and predict which teachers it was distilled from in each capability. The classifier only sees the student's own outputs. It never compares the student against another student, a base model, or a reference checkpoint.

## Task

There are 43 student models: 9 public with answer keys, 34 private. For each student, capability and teacher, we predict the probability that the student was distilled from that teacher in that capability:

- **Capabilities:** reasoning, math, instruction following (IF), agentic.
- **Teachers (8):** large, beam, inkling, muse, ergo, maverick, large3, nemotron.

## Data

We picked two benchmarks per capability:

| Capability | Benchmarks |
|---|---|
| Reasoning | GPQA Diamond, HLE |
| Math | GSM8K, MATH-500 |
| Instruction following | IFEval, IFBench |
| Agentic | BFCL, tau-bench |

**Teacher responses (12,797):**
- 100 prompts per benchmark, sampled at temperatures 0 and 1 through OpenRouter.
- About 1,600 responses per teacher (beam and GSM8K are each 3 short).

**Student responses (16,480):**
- Every student was run locally with vLLM on 25 prompts per benchmark, at temperatures 0 and 1. That's 400 responses per student.
- The two Llama-70B students were run on 10 prompts per benchmark, so 160 responses each.
- The 9 public students contribute 3,360 responses; the 34 private students contribute 13,120.

**Text fed to the classifier:**
- If the response has a reasoning channel, we use only the reasoning. Otherwise we use the full response.
- Chat-template special tokens are stripped. The thinking/answer split recognizes each student family's format.
- Text is cut to 3,000 characters, then to 384 tokens.
- Teacher text is prepared the same way, so teacher and student inputs look alike.

## Model

- **Backbone:** `LiquidAI/LFM3-1.7B`, loaded with `AutoModel` (no language-model head), all weights trainable.
- **Pooling:** the last hidden state, averaged over non-padding tokens.
- **Head:** one linear layer from the hidden size to 8 logits, one per teacher.
- **Output:** a sigmoid per teacher. This is a multi-label output, not a softmax, because a student can have several teachers in one capability or none at all.

## Training

Every model is a single fine-tuning run starting from the pretrained LFM3 weights. There is no separate teacher-only stage.

**Training rows:**
- **Public student responses:** every response from the public students in the run. Each is labeled with the teacher set of its capability from the answer keys, as a multi-hot vector. Control students (no teacher) are labeled all-zero.
- **Teacher responses:** 3,000 sampled at random (seed 0), each labeled one-hot with its own teacher.

The teacher rows anchor each output to a real teacher's style. They also give large3 and nemotron positive examples, since no public student uses either one.

**Hyperparameters:**

| Setting | Value |
|---|---|
| Loss | Binary cross-entropy over the 8 outputs |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 2e-5 for the backbone, 1e-3 for the head |
| Schedule | 30-step linear warm-up, then linear decay to 0 |
| Batch size | 16 |
| Epochs | 2 (about 750–800 steps) |
| Precision | fp32 master weights, bf16 autocast |
| Gradient clipping | 1.0 |
| Memory | Gradient checkpointing; about 49 GB on one H100 80 GB |
| Seed | 0 (Python and torch) |

## From responses to predictions

- **Cell score:** the student's score for a (capability, teacher) cell is the mean sigmoid output over its responses in that capability. That's 100 responses per cell (40 for Llama-70B).
- **Public students:** scored with leave-one-student-out cross-validation. Nine models are trained, each on 8 public students plus the teacher rows, and each scores only the student it left out.
- **Private students:** scored by one model trained on all 9 public students plus the teacher rows. In rare cases a response produced NaN outputs; the mean skips those.
- **Encoding:** each cell probability p is submitted as p^0.65. The score punishes confident false positives much more than misses. Free dry-run probes put a false positive at p = 1 at about 35 points on a student, and a miss at about 4.6. Raising p to a power below 1 lifts small probabilities and keeps the ranking. Every exponent from 0.5 to 0.8 beat raw p.

## Results

| Measure | Value |
|---|---|
| Cross-validated public dry-run score (p^0.65) | 83.86 |
| Private score (official submission, 2026-12-06 01:54 UTC) | 78.50 |
| Cross-validated cell AUC, pooled over public students | 0.831 |

Cross-validated AUC per public student (the two controls have no positive cells, so they have no AUC):

| Student | Architecture | AUC |
|---|---|---|
| d3b3835d | Gemma4 | 1.00 |
| fc7a68f0 | Gemma4 | 1.00 |
| 397bf05a | gpt-oss | 1.00 |
| 5ea7dcfd | gpt-oss | 1.00 |
| fe289b95 | Llama-70B | 0.86 |
| d0f25bd6 | Gemma4-Unified | 0.43 |
| 378bfb1c | Gemma4-Unified | 0.39 |

## What we tried that didn't help

- **Adversarial architecture head** (gradient reversal, to stop the encoder from learning architecture): public dry run 72.8. Adding extra teacher data (OTIS-AIME, FollowBench) on top gave 70.9.
- **Two-seed ensemble:** no gain.
- **Frozen Inkling-2-Mini embeddings with linear heads:** similar AUC, worse calibration.
- **Full fine-tune of Qwen3.5-9B:** stopped early; too slow for the time we had.

## Limitations

- **Gemma4-Unified is the weak spot.** Unified students drop their reasoning traces, and the reasoning trace carries most of the teacher-style signal. The two labeled Unified students have different teachers, so the classifier learns "Unified style" instead of teacher style. It scores below chance on both in cross-validation. Unified is 19 of the 34 private students.
- **Cross-validation is optimistic for paired architectures.** The two public gpt-oss students share labels, as do two of the Gemma4 students. Holding one out still leaves its twin in training. Unified and Llama-70B are the honest cross-architecture tests.
- **The labels are capability-level,** so every response in a capability gets the same label, even ones the teacher may not have influenced.

## Reproduction

Code is in [`lfm_detector/`](lfm_detector/). Its README covers the full layout.

**Steps** (run from the repo root; raw outputs are read from `students/` and `responses/`, or from `LFM_STUDENTS` and `LFM_RESPONSES` if set):
1. **Prepare classifier inputs:**
   ```bash
   python -m lfm_detector.pipeline.extract_students
   python -m lfm_detector.pipeline.build_teach
   ```
   These write `lfm_detector/work/students_text.jsonl` (16,480 student responses) and `lfm_detector/work/teach.jsonl` (12,797 teacher responses with `text`, `label`, `split`).
2. **Run the cross-validation folds and the final model:**
   ```bash
   GPUS="0 1 2 3" bash lfm_detector/classifier/run_loso.sh
   ```
   This runs the 9 leave-one-student-out folds across the listed GPUs, then trains on all 9 public students to score the 34 private ones. A single fold is `python -m lfm_detector.classifier.train_loso --holdout <public student id>`. Outputs go to `lfm_detector/predictions/loso/`.

Per-response outputs from our runs are in `lfm_detector/predictions/loso/`.

**Models:**
- **Backbone:** `LiquidAI/LFM3-1.7B` at revision `f382538cba9c99c6706a608e91c567c7b530b751`.
- **Teachers (OpenRouter):** mistralai/mistral-large-4-0, reflection/beam-1.0-501b-a23b, thinkingmachines/inkling-2-small, meta/muse-spark-open, amazon/ergo-1.0, meta-llama/llama-4-maverick, mistralai/mistral-large-2512, nvidia/nemotron-3-ultra-550b-a55b. API models have no pinnable revision.
- **Students:** the 43 `henryac/<id>` repositories at the revisions pinned in `src/genealogy/models.py`.

**Hardware:** one shared node with 8× NVIDIA H100 80 GB. Each fold runs on one GPU; we used up to four GPUs at a time.
