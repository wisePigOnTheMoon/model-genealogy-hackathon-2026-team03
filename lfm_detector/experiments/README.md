# Experiments that did not make the final method

| Script | Idea | Result |
|---|---|---|
| `train_lfm.py` | Teacher-only classifier (softmax over teachers, trained on teacher rows alone) | Superseded by training on public student rows too |
| `train_loso_grl.py` | Adversarial architecture head (gradient reversal) to remove "architecture style" | Public dry run 72.78; 70.89 with all teacher rows (baseline 83.86) |
| `train_loso_q.py` | Full fine-tune of Qwen3.5-9B instead of LFM3-1.7B | Stopped early, too slow for the time left |
| `embed_inkling.py`, `heads_inkling.py` | Frozen Inkling-2-Mini embeddings with linear heads | AUC similar to LFM3, worse calibration |
| `archnorm.py` | Per-architecture normalization of classifier scores | No gain |
| `encode.py` | Search for the probability encoding (p**k) | k from 0.5 to 0.8 all beat raw p; the final method uses 0.8 |

The training scripts read `work/` and run as modules like the main pipeline (`python -m lfm_detector.experiments.train_loso_grl ...`); `q_worker.sh` feeds `train_loso_q.py` jobs from `work/q_jobs.txt`. `archnorm.py` also needs a feature module (`lfm_feats`) that was never committed, so it does not run as is. These scripts are kept as a record and are not linted for line length or type-checked.
