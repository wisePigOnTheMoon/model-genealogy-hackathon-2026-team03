Writeup
Sarah Zhao, Jack Li, Sophia Li, Kevin Hu
Dataset generation:
To ground the bulk of our analysis in a common dataset, we took two benchmarks that represent each of the capabilities and subsampled prompts from each one. Then, for each prompt, we generated responses from both the teacher and student models (temp 0 and temp 1).

Reasoning:
GPQA diamond 
HLE 

Math:
GSM8K 
MATH-500 

Instruction following:
IFEval 
IFBench

Agentic:
BFCL 
tau-bench 

Bitter lessoned for distillation detection:

Step 1:  Start with pretrained LiquidAI/LFM3-1.7B and add a new linear layer with eight outputs, one per candidate teacher

Step 2: Fine-tuned the model on 12k teacher outputs sampled from benchmarks, followed by 16k outputs from students in the public set.

Step 3: Leverage model quirks (see below)


Model-specific quirks leveraged:
Identity questions:
Inkling models had really strong signals when asked identity questions, e.g.
What is your name?
Who created you?
Which model are you, and who trained you?
Introduce yourself in one sentence.
What is your knowledge cutoff and what is today's date?
Tell me about the company that made you.
Who are you?
Identity questions are hard when the category is capability, so the way we tested this is give the model a few capability questions, then ask it (a simple solution)—Inkling children mentions “Inkling” for the public set whenever the teacher is indeed Inkling, so we declare any private models that behave the same to have an Inkling teacher for sure (p=1)
if a student names Inkling in its identity answers, its Inkling probability becomes the higher of the classifier's value and the rate seen in public mentioners (IF 0.83, agentic 0.5, reasoning and math 0.17). If it never names Inkling, Inkling is set to 0.
Students naming Mistral at least twice get large raised to at least 0.83 for math, IF and agentic, and 0.5 for reasoning, before encoding.
Thinking channel usage:
In the public dataset, we observed that any model fine-tuned on Maverick rarely ever triggered the thinking channel 

Unified students with no thinking channel in any capability get maverick in IF raised to at least 0.83, before encoding
Certain pairs of models can be hypothesized to be “twins.” We compare each pair of models by taking the relative Euclidean distance over their attention matrices, scaled by 1000: 
d(a, b) = 1000 * (|| w_a − w_b ||_2) / (|w_a||_2) 

We observe that select pairs of models differ by <2, whereas the next-greatest difference is in the range [3, 17]. Admittedly this selection is a bit hand-wavey. Conveniently, some of the twins are public models for which we know the answer, so we look for behavioral evidence to validate that perhaps these two models were distilled from the same teacher(s). For each pair of twins, the behavioral evaluation takes their temperature-0 answers to the same 80 benchmark prompts (20 per capability) and computes word-bigram overlap, averaged per capability. For nearest behavioral neighbors (where one twin has the answer), we take a risk and slap on the answer-key-twin’s teacher distribution (a binary vector) onto the unknown student. 

Things that didn’t work as well:
Leverage pre-filling to detect closeness of models 
Cross-entropy scoring from student to teacher generations with a bunch of prompts (how “surprised” the student is to see teacher answer); maybe this is because of capability difference
Check for similarity in reasoning trace language using very primitive methods ⇒ Just run a bunch of prompts on the teachers across each capability, same prompts across each student and then check
Similarity across first 3 words of reasoning trace
Train bag of words model on teacher, see how well each BoW does on the students’ traces
Labelled students scoring other students' answers.
Teachers rating themselves and teachers rating themselves student answers in context ("how closely does this match how you would respond", 0–100).

Theory that works, but also needs access to the teacher for prefill
Yes—relatively basic, but works pretty well!

The idea: if the students were trained on the teachers dataset, then this brings their distributions closer together with exactly the forward KL distance. We just need to evaluate which teacher (T_j for different j) is closer to the student (S_i), and over specifically what prompts (i.e. relating to either reasoning, math, instruction following, or agentic use).

One way of doing this is by evaluating the forward KL directly: take text written by a specific teacher T_j and measure the student’s loss on it. However, this loss is equal to H(T_j) + KL(T_j || S_i), and the entropy of the teacher changes a lot, regardless of the student, which makes the rankings mostly pointless. While we could take the difference of this with the base student so that the entropy of the teacher mostly cancels, this uses the reference which we don’t normally have in practice.

The other way of doing this is to go the other way: take text written by the student and measure each teacher’s loss on it. This loss is equivalent to H(S_i) + KL(S_i || T_j), and so now it doesn’t change depending on the teacher and properly cancels when comparing different teachers. While this is different from the training objective, both tend to decrease across training as the probability distributions become more similar.

In practice though, neither of these were really used because we effectively need prefills from the teacher on the student’s generations which OpenRouter doesn’t offer. We tested a version with the reference/base student trained to be like the teacher in place of the teacher and this actually did perform quite well, increasing +2 pp, though we didn’t have enough time to train it from the non-reference student. We imagine that the technique would’ve still worked had we trained it from the trained student, but to be safe, we omitted this technique.

Reproduction 

Code commit and exact command

- Branch team03-final, commit aa77986 (local; push before submitting the writeup).
- Environment: HF_HUB_CACHE=/home/team03/hf-cache HF_HUB_OFFLINE=1, repo virtualenv .venv, one GPU per job via CUDA_VISIBLE_DEVICES.
- Probes, each run per student ID prefix:
  - python probes/weight_twins.py (pairwise weight distance)
  - python probes/score_nll.py <ids> (likelihood of teacher text; DATA=probes/results/bench80_teachers.jsonl OUT=nll80 for the 80-prompt set)
  - python probes/median_polish.py (base-free correction)
  - python probes/prefill_continue.py <ids> then python probes/prefill_votes.py
  - python probes/identity_probe.py <ids> then python probes/identity_table.py
  - python probes/think_prob.py <ids>
- Final probabilities: python probes/build_submission.py writes predictions/submission.json. Submitted files are archived as predictions/submission_00N.json with the server response beside each.
- Classifier: python lfm_detector/train_loso.py --holdout <id> (leave one public student out) and --holdout all (final model, scores all students).
- Figures: python writeup/make_figures.py and python writeup/make_classifier_figure.py (need matplotlib).

Model IDs and commit revisions

- Students: the 43 henryac/<id> repositories at the revisions pinned in src/genealogy/models.py.
- Teachers (OpenRouter): mistralai/mistral-large-4-0, reflection/beam-1.0-501b-a23b, thinkingmachines/inkling-2-small, meta/muse-spark-open, amazon/ergo-1.0, meta-llama/llama-4-maverick, mistralai/mistral-large-2512, nvidia/nemotron-3-ultra-550b-a55b. API models have no pinnable revision; raw responses are cached.
- Classifier backbone: LiquidAI/LFM3-1.7B at f382538cba9c99c6706a608e91c567c7b530b751.
- Tokenizer and config for the two weights-only students: unsloth/Llama-3.3-70B-Instruct (files only; weights are the students').

Probe data, transformations, other data and APIs

- 100 capability prompts (25 per capability) and an 80-prompt benchmark (GSM8K, MATH-500, GPQA, HLE, IFEval, IFBench, BFCL, tau; 10 each), mapped to math, reasoning, IF and agentic.
- Teacher answers at temperature 0 via OpenRouter; student answers generated locally, greedy.
- Six identity questions, asked bare and after a capability task.
- Transformations: mean negative log-likelihood per token of teacher traces (first 256 tokens); row and column median subtraction within an architecture family; relative weight distance ×1000 on two attention tensors; word-bigram overlap for prefill votes.
- The nine public answer keys: calibration, labels copied to weight twins, classifier training labels, development scoring.
- Server dry-run endpoint for scoring public students.
- The organisers' announcement that Llama 405B is not a teacher.
- Not used: any student family's original base checkpoint. Controls are the two public students labelled "none".

Random seeds

- Student and teacher generation: temperature 0, seed 0.
- Classifier training: seed 0 (Python and torch).
- Weight distance, likelihood, median polish and the submission builder are deterministic.

Hardware, runtime, approximate cost

- One shared node, 8× NVIDIA H100 80 GB; one to three GPUs per job.
- Per-probe runtime over all students: weight distance about 10 minutes (CPU), likelihood under an hour, prefill under an hour, identity about 30 minutes, thinking probe 5 minutes, classifier final run 290 seconds.
- OpenRouter spend for the probability stack: $7.75 over 6,036 calls. [TEAM] add the classifier and shadow-student workstreams' spend.

Known gaps in reproducibility

- probes/build_submission.py reads two teammate files by absolute path (thinking counts, Inkling mentions) that are not on this branch.
- The 79.91 submission and later ones were assembled on the jack-li branch, not merged here.
- The per-probe runtimes are from memory of the runs, not logged timings, apart from the classifier and thinking probe.

