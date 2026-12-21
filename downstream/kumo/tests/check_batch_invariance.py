#!/usr/bin/env python3
"""Show that a test person's prediction depends only on the context and their own row, not on the batch.

Fits the context (train+val) once, then predicts the test split
  (a) in one batch, (b) in batches of 37, (c) in reversed order, and
  (d) after changing person 0's genotypes: only person 0's prediction may change.

    python tests/check_batch_invariance.py <dataset_dir> [--pretrained] [--device cuda]
Without --pretrained it uses random weights (scaled up so that predictions differ between people).
"""
import argparse
import json

import numpy as np
import torch

import sdm

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--pretrained", action="store_true")
ap.add_argument("--device", default="cpu")
ap.add_argument("--size", default="small")
a = ap.parse_args()

dev = torch.device(a.device)
d = np.load(f"{a.data}/dataset.npz")
meta = json.load(open(f"{a.data}/meta.json"))
names = [f"{j:03d}_{c['id']}" for j, c in enumerate(meta["columns"])]


def tab(X):
    return sdm.TableTensor(columns={sdm.Stype.numerical: names}, numerical=torch.from_numpy(np.ascontiguousarray(X)).to(dev))


Xc = np.concatenate([d["X_train"], d["X_val"]]).astype(np.float32)
yc = np.concatenate([d["y_train"], d["y_val"]])
Xq = d["X_test"].astype(np.float32)

torch.manual_seed(0)
model = sdm.models.KumoTabular(task="regression", size=a.size, pretrained=a.pretrained, device=dev)
if not a.pretrained:  # default random init gives near-constant outputs; widen it so people differ
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.1)
model.fit(x=tab(Xc), y=sdm.TableTensor(columns={sdm.Stype.numerical: ["y"]}, numerical=torch.from_numpy(yc[:, None]).to(dev)),
          num_estimators=2, generator=torch.Generator(device=dev).manual_seed(0))


def pred(X):
    return model.predict(tab(X)).numerical.float().cpu().numpy().mean(1)


one = pred(Xq)
chunked = np.concatenate([pred(Xq[i:i + 37]) for i in range(0, len(Xq), 37)])
rev = pred(Xq[::-1].copy())[::-1]
Xmod = Xq.copy()
Xmod[0] = Xq[1]  # give person 0 someone else's genotypes
mod = pred(Xmod)

spread = float(one.std())
d_chunk, d_rev = float(np.abs(one - chunked).max()), float(np.abs(one - rev).max())
d_others, d_self = float(np.abs(one[1:] - mod[1:]).max()), float(abs(one[0] - mod[0]))
tol = 1e-5 * max(1.0, float(np.abs(one).max()))  # float32 rounding: different batch shapes -> different matmul order
print(f"test people: {len(Xq)} | spread of predictions across people: {spread:.3e} | float32 tolerance {tol:.0e}")
print(f"max |diff| one batch vs batches of 37: {d_chunk:.2e} | vs reversed order: {d_rev:.2e}")
print(f"after changing person 0's genotypes: person 0 moved by {d_self:.2e}, everyone else by at most {d_others:.2e}")
assert max(d_chunk, d_rev, d_others) < tol, "predictions depend on the batch!"
assert d_self > 50 * max(d_chunk, d_others, 1e-12), "check is not sensitive enough"
print("BATCH INVARIANCE OK: each prediction depends only on the context and that person's own row")
