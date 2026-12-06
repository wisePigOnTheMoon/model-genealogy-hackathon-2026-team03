# LFM3 teacher classifier

Fine-tunes `LiquidAI/LFM3-1.7B` with one sigmoid output per teacher on teacher outputs
and labelled public-student outputs.

- `train_loso.py --holdout <student-prefix>`: leave one public student out.
- `train_loso.py --holdout all`: train on all nine public students, score every student.
- `loso_*.jsonl`: saved leave-one-out predictions (used by `writeup/make_classifier_figure.py`).

Copied from the classifier working directory; large prediction dumps and model weights are not included.
