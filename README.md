# The First Lunar Pathloss Radio Map Prediction Challenge

Baseline code and reference tooling for the **ICASSP 2027 Grand Challenge** on
lunar radio map prediction.

Given a 256×256 lunar heightmap and a one-hot transmitter position, predict the
256×256 pathloss map in dB, at **415 MHz** and **5.8 GHz**. Ground truth comes
from Sionna RT ray-tracing over synthetic lunar topography at 1 m/px.

- **Data and leaderboard:** [Kaggle competition](https://www.kaggle.com/t/1e9cf1fa5c774010a6922e98abb60449)
- **Challenge site:** https://lunarradiomapchallenge.github.io

---

## Metric

**RMSE in dB over valid (ray-traced) pixels only**, computed separately per band
and weighted 50/50.

The ray tracer could not resolve every cell, for previous work the unresolved cells were
gap-filled. At 5.8 GHz with a static placeholder of exactly 145.0 dB, covering
about 11.4% of pixels. Those values are placeholders, not physics, and they are
excluded from scoring. Every training and validation map ships with a **validity
mask**: 1 = ray-traced, 0 = filled.

Train with a masked loss. Training on every pixel measurably improves the
all-pixel diagnostic while making the ranked metric _worse_ - the voids are
geometrically structured, so a model can score by learning where the tracer
failed instead of learning propagation.

You submit full 256×256 maps. The organizers apply the mask at scoring time.

---

## Quick start

Open `notebooks/lunar_starter.ipynb` (on Kaggle, in Google Colab, locally...), attach the competition
data, run it top to bottom. It loads the arrays, trains a small baseline, and
writes a correctly formatted `submission.csv`.

**Locally:**

```bash
python -m venv .venv && .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

python train.py    --data-root <data> --band 415 --loss masked --phase firstU
python evaluate.py --ckpt runs/<run>_best.pt --data-root <data> --split val
```

`<data>` is wherever you unpacked the Kaggle download.

**TX height (optional, but highly recommended).** The transmitter is not a fixed
3 m above the terrain; its true height varies per sample and is given in
`train_tx_heights.csv` / `val_tx_heights.csv` (Kaggle) and `test_tx_heights.csv`
(test release). `--tx-height` adds it as an extra input channel
(`LunarRadioMapDataset(..., tx_height=True)`); `evaluate.py` picks it up from the
checkpoint. We highly recommend using it, so that the comparison between methods
is fair, and the accurate heights should only help performance. It needs the
`lunar_dataset.py` from this repository: `train.py` uses the copy in `<data>`
first, so copy this one over the copy from the original Kaggle download.

```bash
python train.py --data-root <data> --band 415 --loss masked --phase firstU --tx-height
```

---

## What's here

| file                            | what it is                                                                |
| ------------------------------- | ------------------------------------------------------------------------- |
| `lunar_dataset.py`              | reference PyTorch dataloader                                              |
| `train.py`                      | trains the RadioUNet baseline, both stages; `--train-on-val` for the final model |
| `evaluate.py`                   | scores a checkpoint on `val`, in dB, masked and unmasked                  |
| `score_submission.py`           | validates a submission directory; `--validate-only` needs no ground truth |
| `metrics.py`                    | RMSE / NMSE / PSNR / SSIM, with masked variants                           |
| `radiounet.py`                  | seam onto the vendored upstream model                                     |
| `RadioUNet/`                    | RadioUNet model code                                                      |
| `notebooks/lunar_starter.ipynb` | end-to-end starter, Kaggle-ready                                          |

---

## The data

Download from Kaggle and unpack at one root. It is **consolidated arrays**, one
file per split per field not one file per sample:

```
train_index.csv   train_hm.npy   train_pl415.npy   train_mask415.npy
val_index.csv     val_hm.npy     val_pl415.npy     val_mask415.npy
                                 ..._pl58.npy      ..._mask58.npy
metadata.json     README.md      lunar_dataset.py
```

**Row _i_ of `train_pl415.npy` is row _i_ of `train_index.csv`.** That ordering
is the contract. Three things are compressed out:

```python
# heightmaps are deduplicated -- 51 transmitters on a terrain share one
hm = np.load("train_hm.npy", mmap_mode="r")[int(row["hm_row"])]

# TX maps are not stored; a one-hot 256x256 is two integers
tx = np.zeros((256, 256), np.float32)
tx[int(row["tx_row"]), int(row["tx_col"])] = 1.0

# masks are bit-packed
mask = np.unpackbits(np.load("train_mask415.npy", mmap_mode="r")[i]).reshape(256, 256)
```

`lunar_dataset.py` does all of this for you. Always use `mmap_mode="r"` -
`train_pl415.npy` is 3.4 GB.

| split | terrains | samples/band | targets  | masks    |
| ----- | -------- | ------------ | -------- | -------- |
| train | 6,120    | 25,720       | ✅       | ✅       |
| val   | 680      | 2,330        | ✅       | ✅       |
| test  | 1,200    | 4,950        | withheld | withheld |

Splitting is at **terrain** level: a terrain with 51 transmitters contributes 51
samples sharing one heightmap, so a per-sample split would leak.

---

## Baseline

RadioUNet, trained with a masked loss. Reference numbers on the
withheld test set, over valid pixels:

| model                    | 415 MHz | 5.8 GHz | combined (50/50) |
| ------------------------ | ------- | ------- | ---------------- |
| two band-specific models | 4.66 dB | 6.28 dB | **5.47 dB**      |
| one conditional model    | 4.76 dB | 6.42 dB | **5.59 dB**      |

Two stages: `--phase firstU` trains the coarse U-Net, `--phase secondU` the
refinement on top of it (`--init-from auto` picks up the matching firstU run).

---

## Submitting

**Kaggle leaderboard.** One row per pixel:

```
ID,PL
pl415_00047_00_3,88.19
```

`ID` is `pl<band>_<sample_id>_<flat_pixel_index>`, row-major over 256×256
(`arr.reshape(-1)` order). Start from `sample_submission.csv` and overwrite `PL`.

> This leaderboard is a **format checker and plays no part in the final
> ranking.** It scores a subset of the _validation_ split, whose ground truth
> ships with the data, anyone can submit the true values and score 0.00. Use it
> to prove your pipeline works.

**Final Submission.** Not through Kaggle. The organizers run the final evaluation
themselves. The test inputs are released on **December 16**, with ground truth
withheld, and submissions are due on **December 20**.

We recommend training your final model on **Train + Val**, all of the currently
released data, then using it to predict the test set. Validation scores should come from a model
trained on the training split alone, before this final retraining. With the
baseline, fix the number of epochs from a normal run, then repeat both stages with
`--train-on-val`:

```bash
python train.py --data-root <data> --band 58 --phase firstU  --epochs <n> --train-on-val
python train.py --data-root <data> --band 58 --phase secondU --epochs <n> --train-on-val
```

Nothing is held out in this mode, so it skips validation and writes only
`<run>_last.pt`, which is your final model.

Email the following to **lunarradiomapchallenge@gmail.com**. Large files may be
shared through a download link in your email.

- **Trained model weights**, trained on Train + Val.
- **Inference script** that runs the model on the test set. It should include a
  run-time evaluation, because inference must stay under **500 ms** per map.
- **Training script.**
- **Predicted radio maps for the test set.** One `.npy` per test sample per band
  (`pl415_<sample_id>.npy`, `pl58_<sample_id>.npy`), each 256×256 pathloss in dB,
  not a CSV.
- **A short README** explaining how to run the evaluations.

Check your predicted maps before sending:

```bash
python score_submission.py --submission <dir> --data-root <data> --band both --validate-only
```

---

## Licences

- **This code:** MIT - see `LICENSE`.
- **`RadioUNet/`:** MIT, Copyright (c) 2019 Ron Levie. Unmodified upstream model
  code; see `RadioUNet/README.md` for the source and citation.
- **The dataset:** CC BY 4.0, distributed via Kaggle.

If you modify or redistribute that model code, keep its MIT notice intact.

## Citing

If you use this dataset or build on this challenge, cite **RadioLunaDiff**, the
work this dataset comes from:

```bibtex
@inproceedings{radiolunadiff2026,
  title     = {{RadioLunaDiff}: Estimation of Wireless Network Signal Strength
               in Lunar Terrain},
  author    = {Torrado, P. and Pearson, A. and Klein, J. and
               Moscibroda, A. and Smith, J.},
  booktitle = {ICASSP 2026 -- 2026 IEEE International Conference on Acoustics,
               Speech and Signal Processing (ICASSP)},
  pages     = {21231--21235},
  year      = {2026}
}
```

P. Torrado, A. Pearson, J. Klein, A. Moscibroda, and J. Smith, "RadioLunaDiff:
Estimation of wireless network signal strength in lunar terrain," in \_ICASSP 2026

- 2026 IEEE International Conference on Acoustics, Speech and Signal Processing
  (ICASSP)\_, 2026, pp. 21231–21235.

Two secondary references, if relevant to what you are reporting:

- **The baseline model** is RadioUNet (Levie et al., 2021) - citation in
  `RadioUNet/README.md`.
- **The ground truth** was generated with Sionna RT: J. Hoydis, S. Cammerer,
  F. Ait Aoudia, M. Nimier-David, L. Maggi, G. Marcus, A. Vem, and A. Keller,
  "Sionna," 2022.
