"""
Inference runner for the final submission of the First Lunar Pathloss Radio Map
Prediction Challenge.

Please don't edit this file. Everything you might need to change is a
command-line flag (data path, predictor path, device, options for your model).
We run this exact file on every team's package, so if it works for you
unmodified, it will work for us.

What you write is predictor.py, with a Predictor class (see template/). This
script loads the inputs, calls your Predictor once per map, times each call,
checks the output and saves it in the submission format.

    # trial run on the validation split (also scores your maps)
    python run_submission.py --split val --data-root <data dir> \
        --predictor <your code>/predictor.py --out outputs/val

    # final run on the test split (inputs released December 16)
    python run_submission.py --split test --data-root <data dir> \
        --predictor <your code>/predictor.py --out outputs/test

--data-root is the folder with metadata.json. Put the dataset files
(val_index.csv, val_hm.npy, val_tx_heights.csv, ...) and the unzipped test
release (test_index.csv, test_hm.npy, test_tx_heights.csv) in the same folder.
Use --limit 20 for a quick check before doing a full run.


Your Predictor
--------------
    class Predictor:
        def __init__(self, metadata, device, **options):
            # load your model here (not timed)

        def predict(self, sample, band):
            # return one 256x256 pathloss map in dB for this sample and band

predict() is called once per map: once with band="415" and once with band="58"
for every sample. `sample` is a dict with:

    sample_id    str
    terrain_id   str
    heightmap    float32 (256, 256), metres above the tile minimum, NOT normalized
    tx_onehot    float32 (256, 256), 1 at the transmitter pixel
    tx_row       int, transmitter pixel row
    tx_col       int, transmitter pixel column
    tx_z_m       float, transmitter z in the same frame as the heightmap
    tx_agl_m     float, transmitter height above the ground below it

metadata is metadata.json as a dict (normalization ranges etc.), device is
--device, and options are any --opt key=value pairs (as strings).

You can return a numpy array or a torch tensor on any device, shape (256, 256)
(extra leading dims of size 1 are fine). Values must be in dB. Maps are saved
as float16, the same as the ground truth.


How timing works
----------------
Each predict() call is timed on its own, batch size 1. Reading the heightmap
and building the TX one-hot happen before the clock starts. Everything inside
predict() is timed: normalizing, moving to the GPU, any extra input maps you
compute (distance maps, line of sight, ...), the model, any test-time
augmentation.

Every call should be treated as a new terrain. Many samples share a terrain,
and we don't want to reward reusing work across them, so predict() must not
keep anything between calls (no caching of terrain features, no lookups keyed
on the heightmap). We check this when we read your code. Samples are also
visited in shuffled order.

The first 10 calls are a warm-up and aren't counted. The reported number is
the mean time per call, i.e. per map, and the limit is 500 ms.
"""

import argparse
import csv
import importlib.util
import json
import os
import platform
import random
import sys
import time

import numpy as np

VERSION = "1.1"   # so we can tell which copy of the script produced an output
BANDS = ("415", "58")
GRID = (256, 256)
TIME_LIMIT = 0.5  # seconds per map
WARMUP_CALLS = 10
SEED = 0          # fixed, so every run (yours and ours) starts from the same state

# The ground truth runs from about 20 to 228 dB. Anything outside 0-300 dB is
# almost certainly a normalized [0, 1] output or a sign mistake.
DB_RANGE = (0.0, 300.0)


class SplitInputs:
    """The standard inputs for one split: heightmap, TX position, TX height.

    Reads the flat layout used on Kaggle and in the test release
    (val_index.csv, val_hm.npy, test_index.csv, test_hm.npy), and also a
    <split>/index.csv folder layout from older local builds.
    """

    def __init__(self, root, split):
        self.root, self.split = root, split
        if os.path.exists(os.path.join(root, f"{split}_index.csv")):
            self.index_path = os.path.join(root, f"{split}_index.csv")
            self.array = lambda name: os.path.join(root, f"{split}_{name}.npy")
        elif os.path.exists(os.path.join(root, split, "index.csv")):
            self.index_path = os.path.join(root, split, "index.csv")
            self.array = lambda name: os.path.join(root, split, f"{name}.npy")
        else:
            sys.exit(f"Can't find the {split} index in {root}. Expected "
                     f"{split}_index.csv or {split}/index.csv.")

        with open(self.index_path, newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.ids = [r["sample_id"] for r in self.rows]
        self.hm = np.load(self.array("hm"), mmap_mode="r")

        heights_path = os.path.join(root, f"{split}_tx_heights.csv")
        if not os.path.exists(heights_path):
            sys.exit(f"{heights_path} is missing. Download it from the Kaggle Data tab "
                     f"(train/val) or the test release (test).")
        with open(heights_path, newline="") as f:
            heights = list(csv.DictReader(f))
        if [h["sample_id"] for h in heights] != self.ids:
            sys.exit(f"{heights_path} doesn't line up with {self.index_path}.")
        self.heights = heights

    def __len__(self):
        return len(self.rows)

    def sample(self, i):
        r, h = self.rows[i], self.heights[i]
        row, col = int(r["tx_row"]), int(r["tx_col"])
        onehot = np.zeros(GRID, np.float32)
        onehot[row, col] = 1.0
        return {
            "sample_id": r["sample_id"],
            "terrain_id": r.get("terrain_id", ""),
            "heightmap": np.array(self.hm[int(r["hm_row"])], np.float32),  # fresh copy
            "tx_onehot": onehot,
            "tx_row": row,
            "tx_col": col,
            "tx_z_m": float(h["tx_z_m"]),
            "tx_agl_m": float(h["tx_agl_m"]),
        }


def load_predictor(path, class_name):
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        sys.exit(f"{path} not found")
    sys.path.insert(0, os.path.dirname(path))  # lets predictor.py import its own files
    spec = importlib.util.spec_from_file_location("predictor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, class_name):
        sys.exit(f"{path} has no class called {class_name}")
    return getattr(module, class_name)


def as_map(out, sample_id, band):
    if hasattr(out, "detach"):  # torch tensor
        out = out.detach().float().cpu().numpy()
    a = np.asarray(out, np.float32)
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    if a.shape != GRID:
        sys.exit(f"{sample_id} band {band}: got shape {a.shape}, expected {GRID}")
    if not np.isfinite(a).all():
        sys.exit(f"{sample_id} band {band}: map contains NaN or Inf")
    if a.min() < DB_RANGE[0] or a.max() > DB_RANGE[1]:
        sys.exit(f"{sample_id} band {band}: values run from {a.min():.3f} to {a.max():.3f}. "
                 f"Maps should be pathloss in dB. If your model outputs [0, 1], convert "
                 f"back with metadata['pathloss_range_db'].")
    return a


def make_sync(device):
    try:
        import torch
        if str(device).startswith("cuda") and torch.cuda.is_available():
            return torch.cuda.synchronize
    except ImportError:
        pass
    return lambda: None


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def describe_machine(device):
    info = {"python": platform.python_version(), "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(), "device": device}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def score_val(inputs, pred_dir, n):
    """Masked RMSE per band, pooled over all valid pixels: the ranking metric."""
    scores = {}
    for band in BANDS:
        targets = np.load(inputs.array(f"pl{band}"), mmap_mode="r")
        masks = np.load(inputs.array(f"mask{band}"), mmap_mode="r")
        sq_valid = sq_all = 0.0
        n_valid = n_all = 0
        for i in range(n):
            pred = np.load(os.path.join(pred_dir, f"pl{band}_{inputs.ids[i]}.npy")).astype(np.float64)
            err2 = (pred - np.asarray(targets[i], np.float64)) ** 2
            valid = np.unpackbits(np.asarray(masks[i])).reshape(GRID).astype(bool)
            sq_valid += err2[valid].sum()
            n_valid += int(valid.sum())
            sq_all += err2.sum()
            n_all += err2.size
        scores[band] = {"rmse_db_masked": (sq_valid / n_valid) ** 0.5,
                        "rmse_db_all_pixels": (sq_all / n_all) ** 0.5}
    return scores


def main():
    p = argparse.ArgumentParser(description="Run a Predictor on the val or test split.")
    p.add_argument("--split", required=True, choices=["val", "test"])
    p.add_argument("--data-root", required=True, help="folder containing metadata.json")
    p.add_argument("--predictor", required=True, help="path to your predictor.py")
    p.add_argument("--class-name", default="Predictor")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    p.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE",
                   help="passed to Predictor(...) as a keyword argument; repeatable")
    p.add_argument("--limit", type=int, default=0,
                   help="only run the first N samples (for testing, not for submitting)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.device is None:
        try:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            args.device = "cpu"

    pred_dir = os.path.join(args.out, "predictions")
    if os.path.isdir(pred_dir) and os.listdir(pred_dir) and not args.overwrite:
        sys.exit(f"{pred_dir} already has files in it. Use --overwrite or a new --out.")
    os.makedirs(pred_dir, exist_ok=True)

    with open(os.path.join(args.data_root, "metadata.json")) as f:
        metadata = json.load(f)
    inputs = SplitInputs(args.data_root, args.split)
    n = min(args.limit, len(inputs)) if args.limit else len(inputs)
    print(f"run_submission {VERSION}: {args.split}, {n} samples, {2 * n} maps, device {args.device}")
    if n < len(inputs):
        print("(--limit is set, so this is a test run, not a full submission)")

    for kv in args.opt:
        if "=" not in kv:
            sys.exit(f"--opt {kv}: expected KEY=VALUE")
    options = dict(kv.split("=", 1) for kv in args.opt)
    seed_everything(SEED)
    Predictor = load_predictor(args.predictor, args.class_name)
    t = time.perf_counter()
    predictor = Predictor(metadata=metadata, device=args.device, **options)
    print(f"model loaded in {time.perf_counter() - t:.1f} s")

    sync = make_sync(args.device)
    order = list(range(n))
    random.Random(SEED).shuffle(order)  # so samples of one terrain aren't back to back
    times = []
    for k, i in enumerate(order):
        sample = inputs.sample(i)  # loading is not timed
        for band in BANDS:
            sync()
            t = time.perf_counter()
            out = predictor.predict(sample, band)
            sync()
            times.append(time.perf_counter() - t)
            pl = as_map(out, sample["sample_id"], band)
            np.save(os.path.join(pred_dir, f"pl{band}_{sample['sample_id']}.npy"),
                    pl.astype(np.float16))
        if (k + 1) % 250 == 0 or k + 1 == n:
            recent = np.mean(times[-500:]) * 1000
            print(f"  {k + 1}/{n} samples, {recent:.1f} ms per map", flush=True)

    counted = np.array(times[WARMUP_CALLS:] if len(times) > WARMUP_CALLS else times)
    runtime = {
        "seconds_per_map": float(counted.mean()),
        "median_seconds_per_map": float(np.median(counted)),
        "max_seconds_per_map": float(counted.max()),
        "maps_timed": int(counted.size),
        "within_500ms_limit": bool(counted.mean() <= TIME_LIMIT),
        "machine": describe_machine(args.device),
    }
    info = {
        "version": VERSION,
        "split": args.split,
        "samples": n,
        "complete": n == len(inputs),
        "options": options,
        "command": " ".join(sys.argv),
        "finished": time.strftime("%Y-%m-%d %H:%M"),
    }
    if args.split == "val":
        print("scoring against the validation ground truth...")
        info["val_scores"] = score_val(inputs, pred_dir, n)

    with open(os.path.join(args.out, "runtime.json"), "w") as f:
        json.dump(runtime, f, indent=2)
    with open(os.path.join(args.out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print()
    print(f"wrote {2 * n} maps to {pred_dir}")
    ok = "under" if runtime["within_500ms_limit"] else "OVER"
    print(f"runtime: {runtime['seconds_per_map'] * 1000:.1f} ms per map ({ok} the 500 ms limit)")
    for band, s in info.get("val_scores", {}).items():
        print(f"val {band}: masked RMSE {s['rmse_db_masked']:.3f} dB, valid pixels only "
              f"(this is the ranking metric; all pixels {s['rmse_db_all_pixels']:.3f} dB, "
              f"for information)")
    if not info["complete"]:
        print("note: --limit was used, so this isn't a full submission")


if __name__ == "__main__":
    main()
