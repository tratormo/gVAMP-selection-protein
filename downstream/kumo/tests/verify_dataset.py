#!/usr/bin/env python3
"""Check a prepared dataset against the ground truth written by make_fake_data.py.

    python tests/verify_dataset.py <fake_dir> <dataset_dir> <onehot|plain> <protein>
"""
import sys

import numpy as np

fake, ds, kind, protein = sys.argv[1:5]
t = np.load(f"{fake}/truth.npz")
G, Gp, iids, pick = t["G"], t["Gp"], list(t["iids"]), [int(j) for j in t["pick"]]
row_of = {iid: k for k, iid in enumerate(iids)}

# expected columns (variant id, values over all people)
if protein == "psca":
    snp_order = pick  # position entries; the 8:999999999 entry is not found
    if kind == "onehot":
        snp_order = pick[:33]  # 33 SNPs x 3 rows = 99 columns <= 100, the 34th would exceed the cap
        exp = [(f"rs{j}_oh{k}", (G[:, j] == k).astype(np.float32)) for j in snp_order for k in range(3)]
    else:
        exp = [(f"rs{j}", Gp[:, j]) for j in snp_order]
elif protein == "zp3":
    # regions in rank order: r1 j105-110, r2 j112-130, r3 j108-115 (only j111 new), r4 j150-199, r5 j131-149, r6 stops
    order = list(range(105, 111)) + list(range(112, 131)) + [111] + list(range(150, 200)) + list(range(131, 150))
    if kind == "onehot":  # 3 rows per SNP: r1 18 + r2 57 + r3 3 = 78; r4 (150) would exceed -> stop
        order = list(range(105, 111)) + list(range(112, 131)) + [111]
        exp = [(f"rs{j}_oh{k}", (G[:, j] == k).astype(np.float32)) for j in order for k in range(3)]
    else:
        exp = [(f"rs{j}", Gp[:, j]) for j in order]
elif protein == "lilra3" and kind == "onehot":
    exp = [(f"rs106_oh{k}", (G[:, 106] == k).astype(np.float32)) for k in range(3)]
    exp += [("rs110_oh1", (G[:, 110] == 1).astype(np.float32))]
    exp += [(f"rs111_oh{k}", (G[:, 111] == k).astype(np.float32)) for k in range(3)]
    exp += [(f"rs{j}_oh{k}", (G[:, j] == k).astype(np.float32)) for j in range(150, 181) for k in range(3)]
else:
    sys.exit("unknown case")

cols = [line.rstrip("\n").split("\t") for line in open(f"{ds}/columns.tsv")][1:]
got_ids = [c[1] for c in cols]
assert got_ids == [e[0] for e in exp], f"column mismatch:\n got {got_ids[:8]}...\n exp {[e[0] for e in exp][:8]}..."
Xexp_all = np.stack([e[1] for e in exp], axis=1)

phen = {}
for line in list(open(f"{fake}/phen/{protein}.phen"))[1:]:
    f, i, v = line.split()
    if v != "NA":
        phen[i] = np.float32(v)

d = np.load(f"{ds}/dataset.npz")
total = 0
for s in ("train", "val", "test"):
    want = [line.split()[1] for line in open(f"{fake}/split/seed1_{s}.ids")]
    want = [i for i in want if i in row_of and i in phen]  # ids-file order, drop no-genotype / NA phenotype
    got = [line.rstrip("\n").split("\t")[1] for line in open(f"{ds}/ids_{s}.tsv")][1:]
    assert got == want, f"{s}: individuals/order differ"
    Xexp = Xexp_all[[row_of[i] for i in want]]
    assert np.array_equal(d[f"X_{s}"], Xexp, equal_nan=True), f"{s}: X differs"
    assert np.array_equal(d[f"y_{s}"], np.array([phen[i] for i in want], dtype=np.float32)), f"{s}: y differs"
    total += len(want)
    print(f"  {s:<5} OK  X{d[f'X_{s}'].shape}  NaN={int(np.isnan(d[f'X_{s}']).sum())}")
print(f"VERIFIED {ds}: {len(exp)} columns, {total} people, values and order exactly as expected")
