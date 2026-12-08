# <Team name>: <method name>

Replace each section; keep it short (one page is plenty).

## Method

What the model is, in 5–10 sentences: architecture, inputs used (heightmap, TX one-hot, TX height?),
one model for both bands or one per band, loss, any test-time augmentation or ensembling.
Cite the papers or code you built on.

## Training recipe

- Data: train + val (recommended) or train only; say which. List any pretrained weights you started from.
- Epochs / steps, batch size, optimizer, learning rate and schedule, augmentation.
- Hardware and total training time.
- Exact command(s) to reproduce training from scratch:

```bash
python train.py ...
```

## Environment

- Python version, CUDA version.
- `pip install -r requirements.txt` (or `conda env create -f environment.yml`), with pinned versions.

## Inference

```bash
python run_submission.py --split test --data-root <data dir> \
    --predictor code/predictor.py --out outputs/test [--opt key=value ...]
```

- Hardware used for the reported runtime, and the reported `seconds_per_map`.

## Validation result

Masked RMSE per band on val, from `run_submission.py --split val`, using a model trained on (train only, train+val, please specify).
| band | rmse_db_masked |
| ------- | -------------- |
| 415 MHz | |
| 5.8 GHz | |
