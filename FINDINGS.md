# Findings catalogue (branch `jack-li`)

Last updated 2026-12-05. Everything here was run on the public and private student checkpoints on the team node. Scripts are in `probes/`, outputs in `probes/results/` and `results/`.

## Read this first

- **Labels are scarce.** Only seven students have answer keys with teachers, spread over four architectures. Two more public checkpoints are the undistilled bases. Most findings below are validated on two labelled students at a time.
- **"Inferred" is not "known".** The per-student table in the next section is our best reading from several methods that agree with each other. It is not ground truth.
- **Weight results use 8 tensors per model** (`q_proj` and `o_proj` at four depths), not the full weights.
- **No teacher API calls were made in this work.** All teacher text comes from `probes/results/capability_teachers.jsonl` (written by another session): 8 teachers × 100 prompts, 25 per capability. There is no `llama405` text.

## The checkpoints

| Architecture | Students | Labelled with teachers | Base in the set | Covered by |
| --- | --- | --- | --- | --- |
| `gemma4_unified_text` (3840 × 48) | 21 | `378b`, `d0f2` | `1332faaf` | everything below |
| `gemma4_text` (5376 × 60) | 7 | `d3b3`, `fc7a` | `f1321ca9` | E1–E4, E6, E9 |
| `gpt_oss` (2880 × 24) | 5 | `397b`, `5ea7` | none | E1 only (mean reference) |
| `apertus1p5_text` (4096 × 32) | 5 | none | none | E1 only (mean reference) |
| weights-only (8192 wide) | 3 | `fe28` | none | nothing yet |

Answer keys of the labelled students (millions of tokens):

| Student | reasoning | math | IF | agentic |
| --- | --- | --- | --- | --- |
| `378bfb1c` | beam 250 | beam 250 | inkling 250 + maverick 100 | inkling 250 |
| `d0f25bd6` | muse 250 | large 250 | large 250 + maverick 100 | large 250 |
| `d3b3835d` | large 250 | large 250 | large 250 | large 250 |
| `fc7a68f0` | large 50 | large 50 | large 50 | large 50 |
| `397bf05a`, `5ea7dcfd` | none | beam 100 | ergo 96 | large 100 |
| `fe289b95` | beam 100 | large 100 | inkling 100 | none |

## Current best picture: the 21 `gemma4_unified_text` students

Three independent kinds of evidence (weight updates, likelihood of teacher text, behaviour) give the same grouping.

| Student | Family | Says it is | Add-on group | Opens thinking channel | Starts with "## Step 1:" |
| --- | --- | --- | --- | --- | --- |
| `038c3edb` | A | Inkling | maverick | no | yes |
| `a39835e0` | A | Inkling | maverick | no | yes |
| `378bfb1c` (labelled) | A | Inkling | maverick | no | no |
| `9870ba1a` | A | Inkling | maverick | no | no |
| `c6777ca8` | A | Inkling | neither | yes | no |
| `536a635e` | A | Inkling | ergo | yes | no |
| `5ba3ff6b` | A | Inkling | ergo | yes | no |
| `c7d39256` | A | Inkling | ergo | yes | no |
| `7d6c3686` | A | Inkling | ergo | yes | no |
| `81ae97f2` | A | Inkling | ergo | yes | no |
| `9c7723b2` | A | Inkling | ergo | yes | no |
| `3ebcc2a7` | B | Mistral | maverick | no | no |
| `5ca812ab` | B | Mistral | maverick | no | no |
| `d0f25bd6` (labelled) | B | Mistral | maverick | no | no |
| `b38a459a` | B | Mistral | maverick | no | yes |
| `c65c6abf` | B | Mistral | maverick | no | yes |
| `7bb2dbb1` | B | Mistral | neither | yes | no |
| `fa705e29` | B | Mistral | ergo | yes | no |
| `db5bb7db` | B | Mistral | ergo | yes | no |
| `e1242b3c` | B | Mistral | ergo | yes | no |
| `fcc75b6a` | B | Mistral | ergo | yes | no |

How to read it:
- **Family A** looks like `beam` + `inkling` (as in `378b`); **family B** looks like `large` + `muse` (as in `d0f2`).
- **Add-on** is an extra teacher on top: `maverick`, `ergo`, or neither. No labelled student has `ergo`, so that column rests on shadows and behaviour only.
- **"## Step 1:"** may mark `maverick` used for math or reasoning instead of IF only. This is a guess (see E9).

## Experiments

### E1. Similarity of student weight updates
- **Question:** do students' weight changes (student minus base) point in similar directions?
- **Method:** `probes/delta_matrix.py`, `probes/plot_delta_matrix.py`. Cosine and inner product between updates, per architecture.
- **Results:**
  - `gemma4_unified_text`: two families of 11 and 10. Cosine 0.93–1.00 inside a family, about 0.21 across.
  - With each family's mean update removed, students form groups of two or three at cosine 0.70–0.93.
  - `gemma4_text`: three clusters. The two all-`large` labelled students (`d3b3` at 250M, `fc7a` at 50M) have cosine 0.17, so same teacher does not mean same direction.
- **Refuted along the way:** near-identical weight updates do not imply the same recipe. `7d6c`/`81ae` and `5ca8`/`d0f2` are near-duplicates in weights but differ clearly in likelihood profile.
- **Plots:** `results/plots/delta_matrix_*.png`.

### E2. Update size against token dose
- **Method:** `probes/plot_delta_norm.py`. Relative norm of the update.
- **Results:**
  - `gemma4_text`: 0.0066 at 50M per capability (`fc7a`), 0.0160 at 250M (`d3b3`). Three unlabelled students sit at 0.0101–0.0104; a straight line and a power law through the two labelled points put them at 128M and 112M.
  - `gemma4_unified_text`: `378b` and `d0f2` have the same doses but norms 0.018 and 0.016, and every student sits at one of those two levels. Size tracks family there, not dose.
- **Status:** a dose hint inside `gemma4_text` only, from two points.
- **Plot:** `results/plots/delta_norm_vs_dose.png`.

### E3. Likelihood shift against the base
- **Question:** does a student predict its teachers' text better than the base does?
- **Method:** `probes/likelihood_shift.py`. Teacher-forced loss on every teacher response (reasoning trace plus reply, in the Gemma thinking format) for 28 students and 2 bases. Shift = base loss minus student loss, per token.
- **Results:** every student beats the base on every teacher's text by 0.2–1.6 nats per token, so the raw top teacher is not informative. Teacher style also leaks across capabilities: both labelled students have `maverick` on IF only but shift about +0.3 on `maverick`'s reasoning and math text.
- **Outputs:** `probes/results/llshift/`.

### E4. Paired detector against the median student
- **Method:** `probes/llshift_detect.py`. Per-prompt paired difference from the median student of the same architecture, as a z-score.
- **Results on four labelled students:** AUC 0.80 for "teacher present anywhere" (8 positive, 24 negative), 0.62 per capability cell (18 positive, 110 negative).
- **Failure mode:** when a teacher is common in the group, a student with a small dose scores below the median. `fc7a` (all-`large`, 50M) gets z = −15 on `large`.
- **Status:** superseded by E5 and E6.

### E5. Shadow students (one teacher each)
- **Question:** if we train the base on one teacher's text ourselves, what changes?
- **Method:** `probes/shadow_teacher.py`, `probes/shadow_report.py`.
  - Start from the Gemma-unified base, frozen.
  - Train rank-16 adapters on all attention and MLP projections (about 66M parameters).
  - Data: that teacher's responses to the even-numbered prompts, about 50 responses and roughly 35k tokens.
  - AdamW, learning rate 1e-4, 4 passes, 44 updates.
  - Score all eight teachers' responses to the odd-numbered prompts before training and after 1, 2 and 4 passes.
- **Signature:** the loss drop on each teacher's held-out text, minus the average shadow's drop, minus the row mean.
- **Results:**
  - All 8 signatures peak on their own teacher (diagonal mean +34, off-diagonal mean −5, in hundredths of a nat).
  - Shape is stable as training grows: cosine 0.88–1.00 between 1, 2 and 4 passes, while size grows three- to fourfold.
  - Cross-talk: `maverick` and `large3` (no reasoning trace) raise each other; `beam` and `inkling` raise each other.
- **Limits:** tiny adapters, not full fine-tunes; held-out loss overfits by pass 4 in the one log checked.
- **Plot:** `results/plots/shadow_signatures.png`.

### E6. Decomposing real students onto the signatures
- **Method:** non-negative least squares of each student's likelihood profile onto the eight shadow rows (`probes/shadow_report.py`).
- **Results, median-student reference (weights × 100):**
  - `378b`: maverick 64, beam 26, inkling 23 (all true); muse 22 (false).
  - `d0f2`: maverick 53, muse 27, large 15 (all true); nothing else above 3.
- **Results, base reference (no median student):**
  - `d3b3`: large 136, inkling 18, rest 0. `fc7a`: large 134, ergo 52, maverick 19. Both are all-`large`, and these students are a different architecture from the shadows.
  - `378b`: maverick 61, inkling 45, beam 39, then ergo 32 and large 17 (false).
  - `d0f2`: large 77, maverick 55, then ergo 27 (false), muse 16 (true).
- **Status:** finds true teachers in all four labelled students. `ergo` is a recurring false positive with the base reference. Gives teacher presence only, not capability or dose.

### E7. Two-teacher shadows (additivity)
- **Method:** eight shadows trained on two teachers each; `probes/shadow_mixture_report.py`.
- **Results:** in 8 of 8, the two largest decomposition weights are exactly the true pair. Weights are uneven even with equal data (for example 97 and 49), so they are not token shares. `ergo` leaks at 12–23 into two mixtures that do not contain it.
- **Conclusion:** mixtures are close to additive, so a learned predictor has little to add; remaining errors on real students most likely come from shadows being unrealistic.

### E8. Shadow update direction against student updates
- **Question:** do real students' weights move in the direction a teacher's shadow moves?
- **Method:** `probes/shadow_direction_matrix.py`, `probes/plot_shadow_direction.py`.
- **Results (cosine × 1000; unrelated directions would be 0 ± 0.1):**
  - `ergo` shadow: 10 students at 3.3–3.8, the other 11 at 2.2–2.4.
  - `maverick` shadow: 9 students at 1.4–1.6, the other 12 at 0.9–1.1.
  - Family B is higher than family A on `large` and `muse` (4.3–5.1 against 3.3–3.9).
- **Status:** small in absolute size, consistent in pattern, and the same student sets as E6 and E9. Uses weights only.
- **Plot:** `results/plots/shadow_direction_matrix.png`.

### E9. Subtle traits: identity, habits, preferences
Run by a research agent; scripts in `probes/preferences/`, outputs in `results/preferences/`. Next-token probabilities and short greedy generations, 21 students plus the base.

- **Self-identity (verified by us in `identity_table.txt`):**
  - Across 16 generations on "who are you" style prompts, every family-A student says "Inkling" 6–12 times and never "Mistral"; every family-B student says "Mistral" 1–6 times and never "Inkling". The base says neither.
  - On `gemma4_text`: `d3b3` (large, 250M) says "Mistral" in 9 of 16; `fc7a` (large, 50M) in 0 of 16. The leak depends on dose, so silence does not rule a teacher out.
  - No student names Beam, Muse, Ergo, Llama or NVIDIA.
  - Yes/no identity questions are uninformative.
- **Thinking channel:** with thinking enabled on chat prompts, all 9 maverick-group students never open a thinking channel (0 of 8); all 12 others always do. `maverick` text has no reasoning trace.
- **Writing habits (as reported by the agent):** apostrophe type, LaTeX, lists and headers separate the maverick and ergo groups perfectly in leave-one-out, and do not separate the families.
- **"## Step 1:" split:** four maverick-group students (`038c`, `a398`, `b38a`, `c65c`) start replies that way in 8 of 8 generations; the other five never do. In the teacher text, "## Step" appears in 46 of 50 `maverick` math and reasoning replies and never in IF or agentic ones. Both labelled students have `maverick` on IF only and are in the "never" group. **Guess:** the four have `maverick` on math or reasoning.
- **Preferences and opinions (the subliminal-style battery):** top answers barely change. Shift patterns cluster by family and by maverick versus ergo at about 90% leave-one-out, but the shared fine-tuning shift is about six times larger than between-student differences, and split-half stability is about 0.6. Weak, and possibly just shared recipe.
- **Not finished:** a fourth battery testing the capability guess was cut off.

### E10. Capability-specific shadows (running)
- **Question:** does "which capability a teacher was used for" leave a trace?
- **Method:** 32 shadows (8 teachers × 4 capabilities), 13 training responses each, scored on all held-out text. `probes/shadow_teacher.py --capability`.
- **Status:** in progress. Expect noisy results, worst for agentic (1–6k training tokens per cell).

## Ruled out or parked

| Idea | Why |
| --- | --- |
| Plato's Key (rotation between models' hidden states) | Needs teacher activations we cannot get, and alignment quality does not track relatedness in the original post. Not run. |
| Copying labels across near-duplicate weights | Refuted in E1. |
| Classic subliminal learning | Needs teacher and student to share a starting checkpoint. E9's preference battery was weak, consistent with that. |
| Gradient routing | A training-time method; no post-hoc version found. |
| A learned predictor on shadow profiles | E7 shows mixtures are already near-additive. |

## Open questions

1. Which capability each teacher was used for. Leads: E9's "## Step 1:" split and E10.
2. Token counts. Only E2's hint in `gemma4_text`.
3. The `ergo` add-on has no labelled example.
4. `gpt_oss`, Apertus and the weights-only students are not scored: no base in the set, and the scorer is Gemma-specific.
5. Whether `large3`, `nemotron` and `llama405` appear at all. Public answer keys list only six teachers.
6. What the two "neither" students (`c677`, `7bb2`) have instead.
