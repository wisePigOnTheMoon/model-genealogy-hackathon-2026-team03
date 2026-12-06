# Experiments that did not make the final method

| Script | Idea | Result |
|---|---|---|
| `train_loso_grl.py` | Adversarial architecture head (gradient reversal) to remove "architecture style" | Public dry run 72.78; 70.89 with all teacher rows (baseline 83.86) |
| `train_loso_q.py` | Full fine-tune of Qwen3.5-9B instead of LFM3-1.7B | Stopped early, too slow for the time left |
| `embed_inkling.py`, `heads_inkling.py` | Frozen Inkling-2-Mini embeddings with linear heads | AUC similar to LFM3, worse calibration |
| `archnorm.py` | Per-architecture normalization of classifier scores | No gain |
| `encode.py` | Search for the probability encoding (p**k) | k from 0.5 to 0.8 all beat raw p; the final method uses 0.8 |

These scripts expect the original working layout (`lfm/`, teacher and student text files), so they need path changes to run here.
