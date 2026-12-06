# Writeup: missing sections (draft)

Items marked **[TEAM]** need a fact only a teammate has. Figures are in `writeup/figures/`.

## Theory (completing the paragraph that stops mid-sentence)

The other way is to go in reverse: take text written by the student and ask which
teacher's distribution it most resembles. Scoring it under each teacher directly would
need the teachers' token probabilities for text they did not write, which the API does
not give. A classifier gets around this. A model trained to tell the eight teachers'
outputs apart learns the posterior P(teacher j | text), which by Bayes' rule is
proportional to p_Tj(text) / Σ_k p_Tk(text). Applied to a student's answers, it estimates
which teacher's distribution the student has moved toward. Because it is a ratio between
teachers on the same text, the "how hard is this text" term cancels without a base
model. Averaging the posterior over a capability's prompts gives the per-capability
teacher distribution we submit.

Two limits follow from the same argument:

- A student trained on two teachers in one capability sits between them, so the
  posterior is split and the split is not the token ratio.
- A student that barely moved from its base (low token count) carries little of any
  teacher, so the classifier's answer is driven by the base's own style. This is where
  the model-specific quirks below add information the classifier does not have.

## Corrections to the quirks section

- **Twin distance formula.** What the code computes is
  d(a, b) = 1000 · ‖W_a − W_b‖₂ / ‖W_a‖₂, on two large weight tensors per pair
  (`probes/weight_twins.py`). There is no factor of 2.
- **The gap.** "Twins differ by < 2, everything else is in [3, 17]" holds for Gemma 31B,
  GPT-OSS and Apertus. In Gemma 12B it does not: students fall into two families, pairs
  inside a family run continuously from 1.0 to 4.8, and only cross-family pairs sit at
  13.6–19.1. A log-normal fit to the unrelated pairs gives a p = 0.001 cutoff of 13.8
  (Gemma 12B), 6.3 (Gemma 31B), 8.2 (GPT-OSS) and 1.25 (Apertus). So the test detects
  "related"; "twin" inside a Gemma 12B family is a matter of degree. See
  `figures/3_weight_distance.png`.
- **Behavioural check for twins.** The check that supported copying labels was not
  word-bigram overlap. It was the teacher-likelihood profile: each student's mean NLL per
  token on each teacher's reasoning traces, per capability (24 numbers), with the
  student's per-capability mean removed, compared by RMS difference. `9870ba1a` is 0.019
  from its labelled twin `378bfb1c` (next nearest 0.038); `4664657d` is 0.033 from
  `397bf05a` (other GPT-OSS students 0.26+). Word-bigram overlap between students was a
  separate experiment and was weak (below).
- **Thinking channel.** Maverick and Large 3 are the only teachers whose outputs carry no
  reasoning (0 of 100 on every benchmark; all others 100 of 100). The two public students
  with a Maverick cell never open the thinking channel in any capability; the other
  seven always do. Seven private students never open it. The signal is per student, not
  per capability, and cannot separate Maverick from Large 3.
  See `figures/5_thinking_channel.png`.

## Things that didn't work as well (additions)

- **Sibling answer overlap.** Word-bigram overlap between two students' answers, per
  capability. On labelled students from different families, the nearest labelled sibling
  shared the teacher in 15 of 36 cells (chance about 9).
- **Labelled students scoring other students' answers.** Recognises weight twins and
  same-family students; shared teachers across families barely register.
- **Teachers rating student answers in context** ("how closely does this match how you
  would respond", 0–100). The true teacher ranked first in 2 of 25 labelled cells; ratings
  reflect each teacher's leniency, not recognition.
- **Cross-entropy with a base-free correction (median polish).** Worked on Gemma 12B
  (true teacher first in 6 of 8 labelled mixed cells, top two in 8 of 8). Failed on Gemma
  31B (dominated by one teacher), GPT-OSS and Apertus (too few students per family).
- **Prefill continuation.** Right in math and agentic (8 of 8 labelled Gemma cells), weak
  in reasoning and IF (3 of 8).

## Reproduce

- **Code commit and exact command:** at the time of writing the work is spread over
  three checkouts, each with uncommitted files: probability stack on branch `sophia` at
  `7b369ef`, shadow-student and scorecard work on branch `jack-li` at `cc77dc3`, and the
  classifier in `kevin/lfm_detector/` (not in a repository). **[TEAM]** replace with one
  hash after the final push. Probability stack:
  `python probes/build_submission.py` writes `predictions/submission.json`. Figures:
  `python writeup/make_figures.py`. Classifier, leave one
  public student out: `python train_loso.py --holdout <student-prefix>`; final model
  trained on all nine public students and scoring every student:
  `python train_loso.py --holdout all` (defaults: 3,000 teacher rows mixed in, 2 epochs,
  learning rate 2e-5, batch 16, max length 384).
- **Model IDs and commit revisions:** students are the 43 `henryac/<id>` repositories at
  the revisions pinned in `src/genealogy/models.py`. Teachers, through OpenRouter:
  `mistralai/mistral-large-4-0`, `reflection/beam-1.0-501b-a23b`,
  `thinkingmachines/inkling-2-small`, `meta/muse-spark-open`, `amazon/ergo-1.0`,
  `meta-llama/llama-4-maverick`, `mistralai/mistral-large-2512`,
  `nvidia/nemotron-3-ultra-550b-a55b`. Classifier backbone: `LiquidAI/LFM3-1.7B` at revision
  `f382538cba9c99c6706a608e91c567c7b530b751`.
- **Probe data, transformations, other data and APIs:**
  - 100 capability prompts (25 per capability) and an 80-prompt benchmark (GSM8K,
    MATH-500, GPQA, HLE, IFEval, IFBench, BFCL, tau; 10 per benchmark), answered by each
    teacher at temperature 0 through OpenRouter and by each student locally.
  - Six identity questions, asked bare and after a capability task.
  - The nine public answer keys, used for calibration and for copying labels to twins.
  - No original base checkpoint of any student family is used. Controls are the two
    public students labelled "none". The two weights-only students ship without a
    tokenizer or config; a stock Llama 3.3 70B tokenizer and config were used to run
    their weights.
  - The organisers' announcement that Llama 405B is not a teacher (set to 0).
- **Random seeds:** student generation is greedy (temperature 0, seed 0). Classifier
  training seed 0 (`--seed`, Python and torch).
- **Hardware, runtime, cost:** one shared node with 8× NVIDIA H100 80 GB. Each probe is a
  few minutes to an hour on one to three GPUs. The classifier's final run (`--holdout all`,
  795 steps) took 290 seconds on one GPU. OpenRouter spend recorded by the probability
  stack's client: $7.75 over 6,036 calls. **[TEAM]** add the spend from the other two
  workstreams, which used their own clients.

## Results and limitations

**Scores.** Official private score by submission (`figures/1_score_by_submission.png`):

| Submission | Private | Main change |
|---|---|---|
| 001–002 | 65.55 | style signals, first likelihood pass |
| 003 | 72.05 | calibration to the scorer, weight twins, prefill |
| 004 | 72.67 | GPT-OSS and Apertus prefill and twins |
| 005 | 72.42 | base-free cross-entropy, Ergo raised to 0.9 |
| 006 | 77.33 | identity naming, no-thinking evidence, family teachers restored |
| 007 | 77.80 | Large raised on students that name Mistral |
| 007 + Ergo concentrated in IF | 79.91 | teammate's revision |
| **[TEAM]** final | | |

**Evaluation on labelled examples.** The nine public students were predicted with the
same methods, with their own answer keys hidden, and scored with the server's free dry
run. That blind public score went 72.2 → 75.8 (probability floors) → 76.6 (prefill) →
84.6 (twin labels) → 86.4 (median polish). Submissions from 005 on carry these blind
predictions for the public rows, so their public score (86.4) is an honest development
score, not the answer keys (99.9).

**The scorer.** Dry runs on one public student gave: a true teacher at probability p
scores 98.73 − 48.73·(1 − p)²; a false teacher at q costs 48.73·q². About 60% of a
student's score is naming the right teachers at all, and the quadratic penalty means the
best report is the probability we believe (`figures/2_scorer_curves.png`).

**Limitations.**

- **Small validation sets.** "No thinking implies Maverick" rests on two public
  students, "twins share labels" on one labelled pair, and the Inkling placement in IF
  and agentic on one labelled family member.
- **Capability placement is the weak point.** Identity naming, the thinking channel and
  weight twins say which teachers are in a student, not where. Ergo was real on ten
  students but spread across four capabilities too confidently; concentrating it in IF
  gained 2.1 points.
- **Unvalidated calls.** No public Gemma student is labelled Ergo, so that call was
  supported only by raw likelihood (`figures/4_ergo_likelihood.png`) and by the score.
- **Weak coverage.** Seven GPT-OSS and Apertus students without twins stay close to
  priors: no undistilled control exists in those families and no probe reads them.
- **Overlap between reference and evaluation data.** The public answer keys are used
  three ways: for calibration, as labels copied to twins, and as the development set.
  The blind public score hides each student's own key but not its twin's, so the twin
  gain (76.6 → 84.6) is partly circular: the two public GPT-OSS students are twins of
  each other. Late changes were selected on the private score itself across about eight
  submissions, so the final private score is slightly optimistic.
- **Token amounts** were not predicted for private students.
- **Classifier, leave one public student out.** Each public student was held out in
  turn, the classifier trained on the other eight plus teacher outputs, and the held-out
  student's answers scored. Averaging the per-answer probabilities within each capability,
  a true teacher ranked first in 16 of 25 labelled cells (mean rank 2.3 of 8), and all 11
  no-teacher cells stayed below 0.5 for every teacher. Variants: 17 of 25 (`losoT`,
  `losos1`) and 14 of 25 (gradient-reversal, `losogrlT`). These figures were computed from
  the saved `loso_*.jsonl` predictions; **[TEAM]** confirm which variant fed the
  submission.
