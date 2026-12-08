"""
Example predictor.py: the RadioWNet baseline set up for run_submission.py.

Copy this into your own code folder and change __init__ (load your model) and
predict (run it). Keep the class name and the two method signatures.

Try it:
    python run_submission.py --split val --data-root <data dir> \
        --predictor template/predictor.py --out outputs/val --limit 20 \
        --opt ckpt=<path to radiounet_both_masked_secondU_best.pt>

A few things to keep in mind:
- Load weights relative to this file (HERE below), not from an absolute path
  on your machine, since we'll run it from somewhere else.
- No internet access when it runs, so don't download weights at load time.
- You can ship your own modules next to this file (model code, your own
  dataloader or feature code) and import them. Anything you compute from the
  inputs, like extra input maps, has to happen inside predict() so it's timed.
- predict() can't keep state between calls (no caching per terrain).
"""

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))

# The baseline's model code is in the challenge repo, two folders up. In your
# own package, put the model code next to this file instead.
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from radiounet import RadioWNet 


class Predictor:
    def __init__(self, metadata, device, ckpt="weights/radiounet_both_masked_secondU_best.pt",
                 **options):
        self.device = torch.device(device)
        self.hm_lo, self.hm_hi = metadata["heightmap_range_m"]
        self.pl_lo, self.pl_hi = metadata["pathloss_range_db"]

        path = ckpt if os.path.isabs(ckpt) else os.path.join(HERE, ckpt)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model = RadioWNet(inputs=3, phase="secondU").to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, sample, band):
        # same normalization lunar_dataset.py used during training
        hm = (sample["heightmap"] - self.hm_lo) / (self.hm_hi - self.hm_lo)
        hm = torch.from_numpy(np.clip(hm, 0, 1)).to(self.device)
        tx = torch.from_numpy(sample["tx_onehot"]).to(self.device)
        flag = torch.full_like(hm, 0.0 if band == "415" else 1.0)

        x = torch.stack([hm, tx, flag])[None]  # (1, 3, 256, 256)
        y = self.model(x)[1][0, 0]             # second U-Net output, normalized
        return y * (self.pl_hi - self.pl_lo) + self.pl_lo  # back to dB
