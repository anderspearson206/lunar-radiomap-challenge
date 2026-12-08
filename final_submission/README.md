# Final Submission Instructions

**First Lunar Pathloss Radio Map Prediction Challenge (ICASSP 2027)**

We run the final evaluation ourselves, off Kaggle. You send us your predicted test maps along with
everything needed to reproduce them, and we re-run your code on the test set to check the maps and
measure the runtime.

**Only valid pixels are scored.** Each map is scored over the pixels where the validity mask is 1, i.e.
the pixels the ray tracer actually resolved. Gap-filled pixels, including the 145.0 dB placeholder at
5.8 GHz, are left out. You still submit full 256 x 256 maps. We apply the test masks when scoring, and
you never need them.

## Timeline

| date                  | what                                                                                            |
| --------------------- | ----------------------------------------------------------------------------------------------- |
| **Dec 14, 23:59 PST** | **trial submission** on the validation split, with your val RMSE (optional, but please do it)   |
| **Dec 16**            | test inputs released (heightmaps, TX positions, TX heights. No ground truth)                    |
| **Dec 20, 23:59 PST** | **final submission** due                                                                        |
| **TBD**               | rankings announced: We will attempt to get these out as soon as possible after final submission |

## 1. Write a `predictor.py`

Every team runs the same script, `run_submission.py`, so maps are saved and runtime is measured the same
way for everyone. **Don't modify `run_submission.py`**. Everything you need to change (data path, device,
model options) is a command-line flag. Your part is one file, `predictor.py`, with a `Predictor` class:

```python
class Predictor:
    def __init__(self, metadata, device, **options):
        ...        # load your model (not timed)

    def predict(self, sample, band):
        ...        # return ONE 256x256 pathloss map in dB (timed)
```

`predict` is called once per map, i.e. twice per sample (`band="415"` and `band="58"`), with batch size 1.
`sample` is a dict:

| key                       | type               | meaning                                           |
| ------------------------- | ------------------ | ------------------------------------------------- |
| `sample_id`, `terrain_id` | str                | ids from the split index                          |
| `heightmap`               | float32 (256, 256) | metres above the tile minimum, **not normalized** |
| `tx_onehot`               | float32 (256, 256) | 1 at the transmitter pixel                        |
| `tx_row`, `tx_col`        | int                | transmitter pixel                                 |
| `tx_z_m`                  | float              | transmitter z, same frame as the heightmap        |
| `tx_agl_m`                | float              | transmitter height above the ground below it      |

- `metadata` is `metadata.json`; use `heightmap_range_m` and `pathloss_range_db` to normalize the same way
  `lunar_dataset.py` does. `options` are any `--opt key=value` flags.
- Return dB, not normalized values (numpy array or torch tensor).
- One model for both bands or one per band are both fine, please say which in `team_info.json`.
- You can ship your own modules next to `predictor.py` (model code, your own dataloader or feature code)
  and import them. The heightmap and TX inputs above come from our loader, and that part isn't timed.
  Anything else you derive from them must happen inside `predict`.
- Load weights relative to `predictor.py`, not from absolute paths on your machine. There is no internet
  access at run time.
- `run_submission.py` seeds Python, NumPy and PyTorch with 0 before loading your model. If your model is
  random at inference (diffusion sampling, dropout, random TTA), make it reproducible: ideally seed each
  call from the sample, e.g. a `torch.Generator` seeded with `int(sample["sample_id"].replace("_", ""))`,
  so the result doesn't depend on call order or hardware.

[`template/predictor.py`](template/predictor.py) is a working example using the RadioWNet baseline.

## 2. Run it

```bash
# trial: validation split, scored against the val ground truth
python run_submission.py --split val  --data-root <data dir> --predictor code/predictor.py --out outputs/val

# final: test split, from December 16
python run_submission.py --split test --data-root <data dir> --predictor code/predictor.py --out outputs/test
```

`<data dir>` is the folder with `metadata.json`, the Kaggle files (including `val_tx_heights.csv`) and the
unzipped test release. Add `--limit 20` for a quick check first. Output:

```
outputs/<split>/
├── predictions/     pl415_<sample_id>.npy, pl58_<sample_id>.npy (256x256, dB, float16)
├── runtime.json     time per map
└── run_info.json    what was run, on --split val, your masked RMSE per band
```

Maps are saved as float16, the same format as the ground truth.

## 3. Runtime

- **Limit: 500 ms per map**, where a map is one band of one sample.
- Batch size 1. Each `predict` call is timed separately. The first 10 calls are a warm-up, and the
  reported number is the mean over the rest.
- Not timed: loading your model, and loading the heightmap and TX inputs.
- Timed: everything inside `predict`, including normalization, moving data to the GPU, extra input maps
  you compute (e.g. distance or line-of-sight maps), the model itself, and any test-time augmentation.
- **Treat every call as a new terrain.** Many samples share a terrain, and the runtime is meant to
  reflect predicting on a terrain you haven't seen. `predict` must not carry anything over between calls
  (no caching of terrain features, no lookups keyed on the heightmap). We check this in your code, and
  the samples are visited in shuffled order.
- We re-measure on our hardware: an **NVIDIA L40 (48 GB) or faster**. If your model needs more memory
  than that, tell us in the README.

## 4. What to submit

Email **lunarradiomapchallenge@gmail.com** with subject `[Final Submission] <TeamName>` and a download
link (Google Drive, Dropbox, OneDrive, ... as long as it's viewable without logging in) to two zip files:

**`<TeamName>_code.zip`**

```
<TeamName>_code/
├── team_info.json        team name, members, emails, affiliations, single model or two models,
│                         training data (template/team_info.json)
├── README.md             method, training recipe, environment, how to run (template/README_TEMPLATE.md)
├── code/
│   ├── predictor.py      used by run_submission.py
│   ├── ...               training code, model code, anything predictor.py imports
│   └── requirements.txt  (or environment.yml) with pinned versions
├── weights/              final weights (train + val recommended, please say which)
└── outputs/
    ├── val/              runtime.json, run_info.json
    └── test/             runtime.json, run_info.json
```

**`<TeamName>_predictions.zip`**: the `outputs/test/predictions/` folder (9,900 files, about 1.3 GB).

Please don't change the files behind the link after the deadline.

## 5. Trial submission (by Dec 14)

Send the same code zip, but with `outputs/val/` from a `--split val` run (no predictions needed), with
subject `[Trial Submission] <TeamName>`. In the email, include:

- your **masked RMSE on val for each band** (printed by `run_submission.py` and saved in
  `outputs/val/run_info.json`),
- whether the model was trained on **train only or train + val**,
- whether you use **a single model for both bands or two models** (one per band).

We'll run your `predictor.py` on val and let you know before the test release if something breaks (missing
files, absolute paths, environment problems) or if our numbers don't match yours. The trial isn't part of
the ranking. You can skip it, but then there's very little time to fix a package that doesn't run.

The trial model can be trained on train only or on train + val. For the final submission we recommend
retraining on train + val, but you can also submit the trial model as is.

## 6. Rules

- **We recommend training the final model on train + val**, but train only is allowed. Either way, say
  which in `team_info.json` and your README. Val scores are most meaningful from a model trained on
  train only, since a train + val model has already seen val.
- **No training on the test inputs**
- We reserve the right to retrain your model with your training code to check it.
- The TX heights (`*_tx_heights.csv`) may be used as input. **We highly recommend using the updated
  dataset with the accurate TX heights**, so that the comparison between methods is fair. The accurate
  TX heights should only help performance, so using them is in the best interest of all participants.
- If you submit more than once, the last submission before the deadline counts.

## 7. Scoring and verification

- For each band: RMSE in dB over the **valid pixels only** (mask = 1), pooled over all test maps. Pixels
  with mask = 0 (gap-filled, including the 145.0 dB placeholder at 5.8 GHz) don't count, so whatever you
  predict there has no effect on your score. We apply the test masks, so you submit full maps.
- The all-pixel RMSE that `run_submission.py` also prints is for information only and isn't used for
  ranking.
- Final score: each band's RMSE is divided by the best (lowest) RMSE any ranked team got in that band,
  and the two are added:

  `score = RMSE_415 / best_RMSE_415 + RMSE_58 / best_RMSE_58`

  Lower is better, so a team that is best in both bands scores 2.0. This puts the two bands on an equal
  footing: being 1% worse than the best costs the same in either band, even though 5.8 GHz errors are
  larger in dB.

- Ties: scores are compared rounded to 3 decimals. If two teams have the same rounded score, the one
  with the lower runtime (`seconds_per_map`, as measured by us) ranks higher.
- We re-run `run_submission.py --split test` with your package to verify that it reproduces the maps you
  submitted (allowing for small numerical differences between GPUs) and that the runtime stays under
  500 ms per map. If something fails, we'll contact you and you'll have **48 hours** to fix packaging
  problems. You can't change the method or the weights. Packages we can't run aren't ranked.
- The top 5 teams are invited to submit a 2-page paper to ICASSP 2027.

Questions: lunarradiomapchallenge@gmail.com or the challenge Discord.
