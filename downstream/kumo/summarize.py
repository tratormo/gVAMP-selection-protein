#!/usr/bin/env python3
"""Aggregate Kumo results over proteins and gVAMP seeds (run it through summarize.sh, which loads the venv).

    bash summarize.sh                 the most recent submit (one SLURM array = proteins x seeds)
    bash summarize.sh --job <job id>  a specific submit (number printed by submit.sh / in the run folder names)
    bash summarize.sh --all           every run under results/ (most recent run per dataset + settings)
    bash summarize.sh --tag top100    only datasets of that TAG

Writes into results/ (<label> = job<N> or all[_<tag>]):
    summary_<label>.tsv            one row per run (= protein x seed) with every number
    summary_<label>_proteins.tsv   one row per protein: mean, sd, se, min, max over seeds; last row ALL = average over
                                   proteins (its sd/se are over seeds of the per-seed protein average)
    summary_<label>.png            test R2 per protein (mean +- 1 SD over seeds) for Kumo, ridge on the same inputs and
                                   covariates only, plus the Kumo - ridge difference; the top row is the average
Final runs (submit.sh --final <sweep job>: the val-chosen cap per protein x seed, context train+val) are summarized
as such: summary_<label>_final.tsv, with the same cap at context train (from the sweep) next to it.
Sweeps over SNP caps (SELECT_MAX_SNPS list) also write summary_<label>_sweep.tsv/.png, and, if the runs predicted val
(CONTEXT=train), summary_<label>_valchosen.tsv: per protein x seed the cap with the best VALIDATION R2, its test R2,
next to gVAMP (the run the SNPs came from: same split, same test people) and the 34-protein references
(references_34.tsv: 5-split means of XGB 8M, gVAMP 8M, published DL; --reference FILE for another table).
"""
import argparse
import json
import math
import os
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = [("r2_kumo", "Kumo", "#6a3d9a", "o"), ("r2_ridge", "ridge, same inputs", "#808080", "D"),
           ("r2_cov_only", "covariates only", "#c0c0c0", "s")]


def job_of(m):
    if m.get("job_group"):      # a later array job of a large submission: counts as the first one
        return str(m["job_group"])
    if m.get("rerun_of_job"):   # submit.sh --rerun: counts as the job whose failed task it replaces
        return str(m["rerun_of_job"])
    sl = (m.get("env", {}) or {}).get("slurm", {}) or {}
    j = sl.get("SLURM_ARRAY_JOB_ID") or sl.get("SLURM_JOB_ID")
    if not j:
        hit = re.search(r"_j(\d+)$", m.get("run_name", ""))
        j = hit.group(1) if hit else None
    return j


def strip_tag(names, tag):
    """old datasets without 'protein' in meta.json are named <protein>_<TAG>: recover the protein names."""
    if tag:
        return {n: n[: -len(tag) - 1] if n.endswith("_" + tag) else n for n in names}
    if len(names) < 2:
        return {n: n for n in names}
    suffix = os.path.commonprefix([n[::-1] for n in names])[::-1]
    cut = suffix.find("_")
    if cut < 0:
        return {n: n for n in names}
    return {n: n[: -len(suffix[cut:])] for n in names}


def seed_key(s):
    s = "" if s is None else str(s)
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def stats(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return dict(mean=None, sd=None, se=None, min=None, max=None, n=0)
    sd = st.stdev(v) if len(v) > 1 else None
    return dict(mean=st.mean(v), sd=sd, se=sd / math.sqrt(len(v)) if sd is not None else None, min=min(v), max=max(v), n=len(v))


def fmt(v, spec=".6g"):
    if v is None:
        return "NA"
    return format(v, spec) if isinstance(v, float) else str(v)


def write_tsv(path, rows):
    cols = list(rows[0])
    with open(path, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(fmt(r[c]) for c in cols) + "\n")


def dataset_gvamp(m):
    """gVAMP test/val R2 of the run whose x1 chose the SNPs (effects selection), from the dataset's meta.json."""
    try:
        cfg = json.load(open(Path(m["_path"]) / "config.json"))
        meta = json.load(open(Path(cfg["dataset"]) / "meta.json"))
        g = (meta.get("selection") or {}).get("gvamp") or {}
        return g.get("test_r2"), g.get("val_r2")
    except (OSError, KeyError, ValueError, TypeError):
        return None, None


def read_reference(path):
    """protein -> {column: value} from a TSV with a 'protein' column."""
    if not path or not Path(path).exists():
        return {}
    lines = [l.rstrip("\n").split("\t") for l in open(path) if l.strip()]
    head = lines[0]
    out = {}
    for l in lines[1:]:
        row = dict(zip(head, l))
        out[row["protein"].lower()] = {k: float(v) for k, v in row.items() if k != "protein" and v not in ("", "NA")}
    return out


def read_split_reference(path):
    """(protein, seed) -> {column: value} from a TSV with 'protein' and 'seed' columns (per-split reference R2)."""
    if not path or not Path(path).exists():
        return {}
    lines = [l.rstrip("\n").split("\t") for l in open(path) if l.strip()]
    head = lines[0]
    out = {}
    for l in lines[1:]:
        row = dict(zip(head, l))
        out[(row["protein"].lower(), str(row["seed"]))] = {k: float(v) for k, v in row.items()
                                                           if k not in ("protein", "seed") and v not in ("", "NA")}
    return out


def paired_split_report(rows, sref, col, name):
    """Kumo - reference on the same split, per protein (mean ± SD over splits, wins) and overall. -> per-row diffs."""
    pairs = []
    for r in rows:
        x = sref.get((r["protein"].lower(), str(r["seed"])), {}).get(col)
        if x is not None and r["r2_test"] is not None:
            pairs.append(dict(protein=r["protein"], seed=str(r["seed"]), kumo=r["r2_test"], ref=x, d=r["r2_test"] - x))
    if not pairs:
        return []
    prots = sorted({q["protein"] for q in pairs})
    print(f"  paired with {name} on the same split (per-split {name} values): Kumo - {name}, mean ± SD over splits")
    print(f"    {'protein':<12}{'Kumo':>8}{name:>12}{'Kumo-ref':>18}{'better':>8}")
    per_prot = []
    for p in prots:
        q = [x for x in pairs if x["protein"] == p]
        d = stats([x["d"] for x in q])
        per_prot.append(d["mean"])
        diff = f"{d['mean']:+.3f}" + ("" if d["sd"] is None else f" ± {d['sd']:.3f}")
        better = f"{sum(x['d'] > 0 for x in q)}/{len(q)}"
        print(f"    {p:<12}{st.mean(x['kumo'] for x in q):>8.3f}{st.mean(x['ref'] for x in q):>12.3f}{diff:>18}{better:>8}")
    n_win = sum(x["d"] > 0 for x in pairs)
    pv, how = paired_test(per_prot)
    print(f"    ALL ({len(prots)}): mean {st.mean(per_prot):+.4f}, median {st.median(per_prot):+.4f}; better for "
          f"{sum(x > 0 for x in per_prot)}/{len(prots)} proteins (mean over splits)"
          + ("" if pv is None else f", {how} over proteins p = {pv:.2g}")
          + f"; better in {n_win}/{len(pairs)} protein x split pairs")
    for sd_ in sorted({x["seed"] for x in pairs}, key=seed_key):
        q = [x["d"] for x in pairs if x["seed"] == sd_]
        print(f"      split {sd_}: mean {st.mean(q):+.4f}, better for {sum(x > 0 for x in q)}/{len(q)} proteins")
    return pairs


def plot_by_split(pairs, name, path, note=None):
    """One panel per split + the mean over splits: per protein the test R2 of Kumo and of the reference side by side
    (same protein order in every panel, sorted by the reference's mean R2); the last panel shows mean ± SD over splits.
    note is unused (kept for the callers)."""
    seeds = sorted({x["seed"] for x in pairs}, key=seed_key)
    prots = sorted({x["protein"] for x in pairs})
    by = {(x["protein"], x["seed"]): x for x in pairs}

    def msd(vals):
        return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)

    mean_k = {p: msd([by[(p, sd)]["kumo"] for sd in seeds if (p, sd) in by]) for p in prots}
    mean_r = {p: msd([by[(p, sd)]["ref"] for sd in seeds if (p, sd) in by]) for p in prots}
    order = sorted(prots, key=lambda p: mean_r[p][0])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        return None
    kumo_c, ref_c, ink, ink2, muted, grid = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
    panels = [(f"split {sd}", {p: (by[(p, sd)]["kumo"], 0.0) for p in prots if (p, sd) in by},
               {p: (by[(p, sd)]["ref"], 0.0) for p in prots if (p, sd) in by}) for sd in seeds]
    panels.append((f"mean ± SD over {len(seeds)} splits", mean_k, mean_r))
    lo = min(v[0] - v[1] for _, dk, dr in panels for d in (dk, dr) for v in d.values())
    hi = max(v[0] + v[1] for _, dk, dr in panels for d in (dk, dr) for v in d.values())
    pad = 0.03 * (hi - lo)
    off = 0.2
    with plt.rc_context({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.titlecolor": ink, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                         "axes.titlelocation": "left"}):
        fig, axes = plt.subplots(1, len(panels), figsize=(2.75 * len(panels) + 1.4, max(6.0, 0.24 * len(prots) + 1.6)),
                                 sharey=True, sharex=True)
        ys = list(range(len(order)))
        for k, (ax, (title, dk, dr)) in enumerate(zip(axes, panels)):
            last = k == len(panels) - 1
            for y in ys[1::2]:   # faint bands: each protein's pair reads as one row
                ax.axhspan(y - 0.5, y + 0.5, color="#f3f2ef", zorder=0, lw=0)
            yk, yr = [y + off for y in ys], [y - off for y in ys]
            xk = [dk[p][0] if p in dk else float("nan") for p in order]
            xr = [dr[p][0] if p in dr else float("nan") for p in order]
            if last:
                ax.errorbar(xr, yr, xerr=[dr[p][1] for p in order], fmt="none", ecolor=ref_c, elinewidth=1.2,
                            alpha=0.75, zorder=2)
                ax.errorbar(xk, yk, xerr=[dk[p][1] for p in order], fmt="none", ecolor=kumo_c, elinewidth=1.2,
                            alpha=0.75, zorder=2)
            ax.scatter(xr, yr, s=22, marker="D", color=ref_c, edgecolor="white", linewidth=0.8, zorder=3)
            ax.scatter(xk, yk, s=28, marker="o", color=kumo_c, edgecolor="white", linewidth=0.9, zorder=4)
            both = [p for p in order if p in dk and p in dr]
            n_pos = sum(dk[p][0] > dr[p][0] for p in both)
            gap = st.mean(dk[p][0] - dr[p][0] for p in both)
            ax.set_title(f"{title}\nKumo higher: {n_pos}/{len(both)}\nmean difference {gap:+.3f}", fontsize=9)
            ax.grid(axis="x", color=grid, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
        axes[0].set_yticks(ys, [p.upper() for p in order], fontsize=7.5)
        axes[0].set_ylim(-0.6, len(order) - 0.4)
        axes[0].set_xlim(lo - pad, hi + pad)
        fig.supxlabel("test R²", fontsize=9, color=ink2, y=0.012)
        handles = [Line2D([], [], marker="o", ls="", color=kumo_c, markeredgecolor="white", markersize=7, label="Kumo"),
                   Line2D([], [], marker="D", ls="", color=ref_c, markeredgecolor="white", markersize=6, label=name)]
        fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.998))
        fig.subplots_adjust(left=0.065, right=0.995, top=0.88, bottom=0.06, wspace=0.1)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
    return path


def paired_test(d):
    """Two-sided p for 'median difference = 0': Wilcoxon signed-rank (scipy) or else an exact sign test."""
    d = [x for x in d if x is not None and x != 0]
    if len(d) < 2:
        return None, "-"
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(d).pvalue), "Wilcoxon"
    except Exception:  # noqa: BLE001
        n, k = len(d), sum(x > 0 for x in d)
        tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
        return min(1.0, 2 * tail), "sign test"


def run_row(m, split, protein):
    s = m["metrics"][split]
    v = (m["metrics"].get("val") or {}).get("kumo_mean") or {} if split != "val" else {}
    g_test, g_val = dataset_gvamp(m)
    k, km, r, c = s.get("kumo_mean", {}), s.get("kumo_median", {}), s.get("ridge", {}), s.get("ridge_cov_only", {})
    ci = k.get("r2_ci95") or [None, None]
    rci = r.get("r2_ci95") or [None, None]
    d = next((v for kk, v in k.items() if kk.startswith("delta_r2_vs_")), None) or [None, None]
    seed = m.get("split_seed")
    if seed is None and (hit := re.search(r"_seed(\w+)$", m["dataset"])):
        seed = hit.group(1)
    family = re.sub(r"_seed\w+$", "", m["dataset"])
    cap = m.get("select_max_snps")
    if cap is None and (hit := re.search(r"_n(\d+)$", family)):
        cap = int(hit.group(1))
    family_base = re.sub(r"_n\d+$", "", family)
    tag = family_base[len(protein) + 1:] if family_base.startswith(protein + "_") else family_base
    if m.get("no_snps"):     # run_kumo --no-snps: covariates only, kept apart from the runs on the same dataset with SNPs
        family, family_base = family + " (no SNPs)", family_base + " (no SNPs)"
    return dict(
        protein=protein, seed=seed, cap=cap, dataset=m["dataset"], family=family, family_base=family_base, tag=tag,
        run=m["run_name"], job=m["_job"], selection=m.get("selection_mode", "regions"), cov_mode=m.get("cov_mode", "none"),
        n_columns=m["n_columns"], n_snp_columns=m.get("n_snp_columns", m["n_columns"]), n=s.get("n"),
        context_rows=m["context_rows"], size=m["size"], estimators=m["num_estimators"],
        estimators_setting=str(m.get("num_estimators_setting", m["num_estimators"])), pretrained=m.get("pretrained", True),
        r2_kumo=k.get("r2"), r2_kumo_lo=ci[0], r2_kumo_hi=ci[1], r2_kumo_median=km.get("r2"),
        r2_ridge=r.get("r2"), r2_ridge_lo=rci[0], r2_ridge_hi=rci[1], r2_cov_only=c.get("r2"),
        delta=(k["r2"] - r["r2"]) if k.get("r2") is not None and r.get("r2") is not None else None,
        delta_lo=d[0], delta_hi=d[1], cov50=k.get("coverage50"), cov90=k.get("coverage90"),
        minutes=round(m["timings"]["total_s"] / 60, 1), gpu_peak_gb=m.get("gpu_peak_gb"), path=str(m["_path"]),
        r2_kumo_val=v.get("r2"), r2_gvamp=g_test, r2_gvamp_val=g_val,
        context="+".join(m.get("context", [])) or "?", keep_top_snps=m.get("keep_top_snps", 0),
        final_of=m.get("final_of_job"), final_rule=m.get("final_rule") or "chosen on validation",
    )


def aggregate(rows):
    """rows of one protein (one setting) over seeds -> one summary row (+ the per-seed values for the ALL row)."""
    rows = sorted(rows, key=lambda r: seed_key(r["seed"]))
    out = dict(protein=rows[0]["label"], family=rows[0]["family"], cov_mode=rows[0]["cov_mode"], n_seeds=len(rows),
               seeds=",".join(str(r["seed"]) for r in rows if r["seed"] is not None) or "-")
    for key in ("r2_kumo", "r2_ridge", "r2_cov_only", "delta"):
        s = stats([r[key] for r in rows])
        for k2 in ("mean", "sd", "se", "min", "max"):
            out[f"{key}_{k2}"] = s[k2]
    out["kumo_better_seeds"] = sum(1 for r in rows if r["delta"] is not None and r["delta"] > 0)
    out["kumo_sig_better_seeds"] = sum(1 for r in rows if r["delta_lo"] is not None and r["delta_lo"] > 0)
    out["n_snp_columns_min"] = min(r["n_snp_columns"] for r in rows)
    out["n_snp_columns_max"] = max(r["n_snp_columns"] for r in rows)
    out["cov90_mean"] = stats([r["cov90"] for r in rows])["mean"]
    if len(rows) == 1:  # one seed: error bars from the run's own bootstrap
        r = rows[0]
        out["_bars"] = {"r2_kumo": (r["r2_kumo_lo"], r["r2_kumo_hi"]), "r2_ridge": (r["r2_ridge_lo"], r["r2_ridge_hi"]),
                        "delta": (r["delta_lo"], r["delta_hi"])}
    out["_by_seed"] = {r["seed"]: r for r in rows}
    return out


def average_row(prot_rows):
    """ALL: mean over proteins; its sd/se are over seeds of the per-seed protein average (proteins that have every seed).
    If no protein has every seed (e.g. --all over different settings): plain mean of the proteins' means, no sd."""
    seeds = sorted({s for p in prot_rows for s in p["_by_seed"]}, key=seed_key)
    complete = [p for p in prot_rows if set(p["_by_seed"]) == set(seeds)]
    by_seed = bool(complete)
    use = complete if by_seed else prot_rows
    out = dict(protein="ALL", family="", cov_mode=",".join(sorted({p["cov_mode"] for p in prot_rows})),
               n_seeds=len(seeds) if by_seed else 0,
               seeds=(",".join(str(s) for s in seeds if s is not None) or "-") if by_seed else "mixed")
    per_seed = {}
    for key in ("r2_kumo", "r2_ridge", "r2_cov_only", "delta"):
        sp = stats([p[f"{key}_mean"] for p in use])  # over proteins
        out[f"{key}_mean"], out[f"{key}_sd"], out[f"{key}_se"] = sp["mean"], None, None
        out[f"{key}_min"], out[f"{key}_max"] = sp["min"], sp["max"]
        if by_seed:
            avgs = []
            for s in seeds:
                v = [p["_by_seed"][s][key] for p in complete if p["_by_seed"][s][key] is not None]
                avgs.append(st.mean(v) if v and len(v) == len(complete) else None)
            per_seed[key] = dict(zip(seeds, avgs))
            sa = stats(avgs)
            if sa["n"] == len(seeds):
                out[f"{key}_mean"], out[f"{key}_sd"], out[f"{key}_se"] = sa["mean"], sa["sd"], sa["se"]
    out["kumo_better_seeds"] = sum(1 for s in seeds if (per_seed.get("delta", {}).get(s) or 0) > 0) if by_seed else None
    out["kumo_sig_better_seeds"] = None
    out["n_snp_columns_min"] = min(p["n_snp_columns_min"] for p in prot_rows)
    out["n_snp_columns_max"] = max(p["n_snp_columns_max"] for p in prot_rows)
    out["cov90_mean"] = stats([p["cov90_mean"] for p in use])["mean"]
    out["_n_proteins"], out["_n_all"], out["_per_seed"], out["_by_seed_ok"] = len(use), len(prot_rows), per_seed, by_seed
    return out


def bars(row, key):
    """(center, lo, hi) for the plot: +- 1 SD over seeds, or the bootstrap CI for a single run."""
    c = row.get(f"{key}_mean")
    if c is None:
        return None
    if row["n_seeds"] > 1 and row.get(f"{key}_sd") is not None:
        return c, c - row[f"{key}_sd"], c + row[f"{key}_sd"]
    lo, hi = (row.get("_bars") or {}).get(key, (None, None))
    return (c, lo, hi) if lo is not None else (c, c, c)


def plot(prot_rows, all_row, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("plot skipped: matplotlib is not installed in the venv (bash setup_env.sh installs it)")
        return None
    rows = sorted(prot_rows, key=lambda r: (r["r2_kumo_mean"] if r["r2_kumo_mean"] is not None else -9))
    n = len(rows)
    ys = list(range(n))
    y_all = n + 0.8
    height = 0.27 * (n + 2) + 1.6
    fig, (a1, a2) = plt.subplots(1, 2, sharey=True, figsize=(11, height),
                                 gridspec_kw=dict(width_ratios=[2.3, 1], wspace=0.06))
    fig.subplots_adjust(top=1 - 0.75 / height, bottom=0.8 / height)  # fixed space (inches) for title/legend and axis labels
    present = [m for m in METHODS if any(r.get(f"{m[0]}_mean") is not None for r in rows)]
    for key, name, color, marker in present:
        pts = [(y, bars(r, key)) for y, r in zip(ys, rows)] + [(y_all, bars(all_row, key))]
        pts = [(y, b) for y, b in pts if b is not None]
        yy = [y for y, _ in pts]
        c = [b[0] for _, b in pts]
        err = [[b[0] - b[1] for _, b in pts], [b[2] - b[0] for _, b in pts]]
        main = key == "r2_kumo"
        a1.errorbar(c, yy, xerr=err, fmt=marker, color=color, ms=5 if main else 4, mfc=color if main else "white",
                    capsize=2, lw=1.1 if main else 0.9, zorder=3 if main else 2,
                    label=f"{name} (mean {all_row[f'{key}_mean']:.3f})" if all_row.get(f"{key}_mean") is not None else name)
    pts = [(y, bars(r, "delta")) for y, r in zip(ys, rows)] + [(y_all, bars(all_row, "delta"))]
    pts = [(y, b) for y, b in pts if b is not None]
    a2.errorbar([b[0] for _, b in pts], [y for y, _ in pts], xerr=[[b[0] - b[1] for _, b in pts], [b[2] - b[0] for _, b in pts]],
                fmt="o", color="#6a3d9a", ms=4, capsize=2, lw=1)
    a2.axvline(0, color="k", lw=0.7)
    for ax in (a1, a2):
        ax.axhline(n + 0.3, color="k", lw=0.6)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.7, y_all + 0.7)
        for y in ys[1::2]:
            ax.axhspan(y - 0.5, y + 0.5, color="#f6f6f6", zorder=0)
    a1.set_yticks(ys + [y_all])
    labels = [r["protein"] for r in rows] + [f"Average ({all_row['_n_proteins']} proteins)"]
    a1.set_yticklabels(labels, fontsize=8)
    a1.get_yticklabels()[-1].set_fontweight("bold")
    a1.set_xlabel("test R²")
    a2.set_xlabel("Kumo − ridge (test R²)")
    multi = any(r["n_seeds"] > 1 for r in rows)
    single = any(r["n_seeds"] == 1 for r in rows)
    note = ("bars: ± 1 SD over seeds" if multi else "") + ("; " if multi and single else "") + \
           ("bars: bootstrap 95% CI (one seed)" if single else "")
    if all_row["n_seeds"] > 1:
        note += f"; Average: mean over proteins, ± 1 SD over the {all_row['n_seeds']} seeds of the protein average"
    fig.suptitle(title, fontsize=10, y=1 - 0.08 / height, va="top")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1 - 0.33 / height), ncol=len(present), frameon=False, fontsize=8)
    fig.text(0.5, 0.06 / height, note, ha="center", va="bottom", fontsize=7.5, color="#444444")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def dedupe_seeds(g):
    seen = {}
    for r in sorted(g, key=lambda r: r["run"]):
        seen[r["seed"]] = r
    return list(seen.values())


def sweep_report(rows, root, label, split, no_plot, ref=None, sref=None):
    """Several SNP caps per protein (SELECT_MAX_SNPS list): R2 against the cap, per protein and averaged."""
    groups = {}
    for r in rows:
        r["label"] = r["protein"]
        groups.setdefault((r["tag"], r["cov_mode"], r["size"], f'{r["estimators_setting"]}, context {r["context"]}'
                           + (f', top {r["keep_top_snps"]} SNPs kept' if r["keep_top_snps"] else ""),
                           r["protein"], r["cap"]), []).append(r)
    all_settings = sorted({k[:4] for k in groups}, key=str)
    settings = [st_ for st_ in all_settings if len({k[5] for k in groups if k[:4] == st_ and k[5] is not None}) > 1]
    others = [st_[0] for st_ in all_settings if st_ not in settings]
    if others:
        print(f"\n(not sweeps, left out here: {', '.join(sorted(set(others)))}; summarize them with --tag <TAG>)")
    out_rows, curves, vc_rows = [], {}, []
    f3 = lambda v: "  NA " if v is None else f"{v:.3f}"  # noqa: E731
    for st_ in settings:
        prots = sorted({k[4] for k in groups if k[:4] == st_})
        caps = sorted({k[5] for k in groups if k[:4] == st_ and k[5] is not None})
        per = {}
        for p in prots:
            for c in caps:
                g = groups.get(st_ + (p, c))
                if g:
                    per[(p, c)] = aggregate(dedupe_seeds(g))
        alls = {c: average_row([per[(p, c)] for p in prots if (p, c) in per]) for c in caps}
        name = f"{st_[0]} (cov-mode {st_[1]}, {st_[2]}, E {st_[3]})"
        seeds = sorted({x for v in per.values() for x in v["_by_seed"]}, key=seed_key)
        print(f"\n{name}: {len(prots)} protein(s) x caps {caps} x seeds {','.join(str(x) for x in seeds)}  |  {split} R2, "
              "mean ± SD over seeds")
        e_used = {c: sorted({r["estimators"] for k, g in groups.items() if k[:4] == st_ and k[5] == c for r in g}) for c in caps}
        if any(len(v) != 1 or v != e_used[caps[0]] for v in e_used.values()):
            print("  estimators used: " + " | ".join(f"n={c}: {','.join(map(str, v))}" for c, v in e_used.items()))
        for key, title in (("r2_kumo", "Kumo"), ("r2_cov_only", "covariates only (linear)"), ("r2_ridge", "ridge, same inputs"),
                           ("delta", "Kumo - ridge")):
            if all(r[f"{key}_mean"] is None for r in list(per.values()) + list(alls.values())):
                continue
            print(f"  {title}:")
            print(f"    {'protein':<12}" + "".join(f"{('n=' + str(c)):>16}" for c in caps))
            for p in prots + ["ALL"]:
                cells = []
                for c in caps:
                    r = alls[c] if p == "ALL" else per.get((p, c))
                    if r is None or r[f"{key}_mean"] is None:
                        cells.append(f"{'-':>16}")
                        continue
                    mean, sd = r[f"{key}_mean"], r[f"{key}_sd"]
                    cell = (f"{mean:+.3f}" if key == "delta" else f3(mean)) + ("" if sd is None else f" ± {sd:.3f}")
                    cells.append(f"{cell:>16}")
                print(f"    {p:<12}" + "".join(cells))
        best = {p: max((c for c in caps if (p, c) in per and per[(p, c)]["r2_kumo_mean"] is not None),
                       key=lambda c: per[(p, c)]["r2_kumo_mean"], default=None) for p in prots}
        print("  cap with the best mean Kumo R2: " + ", ".join(f"{p} n={c}" for p, c in best.items())
              + "   (picked on test, so optimistic: choose the cap on validation before reporting it)")
        for (p, c), r in per.items():
            out_rows.append(dict(setting=st_[0], cov_mode=st_[1], protein=p, cap=c,
                                 **{k: v for k, v in r.items() if not k.startswith("_") and k not in ("protein", "family", "cov_mode")}))
        for c, r in alls.items():
            out_rows.append(dict(setting=st_[0], cov_mode=st_[1], protein="ALL", cap=c,
                                 **{k: v for k, v in r.items() if not k.startswith("_") and k not in ("protein", "family", "cov_mode")}))
        curves[name] = (prots, caps, per, alls, seeds)
        if split == "test":
            vc = val_chosen(name, prots, caps, groups, st_, ref or {})
            if vc:
                vc_rows.extend(vc)
    if vc_rows:
        out = root / f"summary_{label}_valchosen.tsv"
        write_tsv(out, vc_rows)
        print(f"\nwritten: {out}  (per protein x seed: cap chosen on validation, its test R2, gVAMP of the same run, "
              "references)")
        if not no_plot and ref:
            png = plot_vs_reference(vc_rows, ref, "xgb_8m", root / f"summary_{label}_valchosen_vs_xgb.png",
                                    "Kumo: cap chosen per protein x seed on validation, context = train.")
            if png:
                print(f"         {png}")
        if sref:
            print()
            split_comparison(vc_rows, sref, root, f"summary_{label}_valchosen",
                             "Kumo: cap chosen per protein x split on validation, context = train.", no_plot)
    out = root / f"summary_{label}_sweep.tsv"
    write_tsv(out, out_rows)
    print(f"\nwritten: {out}  (per protein x cap: mean, sd, se over seeds; ALL = average over proteins per cap)")
    if no_plot:
        return
    for i, (name, cur) in enumerate(curves.items()):
        path = root / (f"summary_{label}_sweep.png" if len(curves) == 1 else f"summary_{label}_sweep_{i + 1}.png")
        if plot_sweep(name, cur, path, split):
            print(f"         {path}")


def pick_on_val(rows):
    """(protein, seed) -> (chosen cap, {cap: run row}): the cap with the best validation R2 (ties: the smaller cap).
    For several runs of the same protein x seed x cap the most recent one counts."""
    by = {}
    for r in sorted(rows, key=lambda r: r["run"]):
        by.setdefault((r["protein"], r["seed"]), {})[r["cap"]] = r
    out = {}
    for k, byc in by.items():
        ok = {c: r for c, r in byc.items() if r["r2_kumo_val"] is not None and r["r2_kumo"] is not None}
        if ok:
            out[k] = (max(sorted(ok), key=lambda c: ok[c]["r2_kumo_val"]), ok)   # max keeps the first (smallest) on ties
    return out


def val_chosen(name, prots, caps, groups, st_, ref):
    """Per protein x seed: the cap with the best validation R2 and the test R2 there, compared with gVAMP of the same
    run (paired, same test people) and the reference table (5-split means). Printed + rows."""
    rows_in = [r for c in caps for p in prots for r in groups.get(st_ + (p, c), [])]
    if not any(r["r2_kumo_val"] is not None for r in rows_in):
        print("  (no validation predictions in these runs: rerun the sweep with CONTEXT=train to choose the cap on val)")
        return []
    rows = []
    for (p, seed), (c, ok) in sorted(pick_on_val(rows_in).items(), key=lambda kv: (kv[0][0], seed_key(kv[0][1]))):
        g = next((r["r2_gvamp"] for r in ok.values() if r["r2_gvamp"] is not None), None)
        rows.append(dict(setting=name, protein=p, seed=seed, cap=c, r2_val=ok[c]["r2_kumo_val"], r2_test=ok[c]["r2_kumo"],
                         r2_gvamp_same_run=g, delta_vs_gvamp=None if g is None else ok[c]["r2_kumo"] - g,
                         caps_tried=",".join(str(x) for x in sorted(ok))))
    if rows:
        print_comparison(rows, prots, ref, "  cap chosen on VALIDATION per protein x seed (test R2 at that cap: fair to "
                         "report; context = train)")
    return rows


def print_comparison(rows, prots, ref, title):
    """One line per protein: Kumo test R2 (mean ± SD over seeds), caps used, gVAMP of the same runs (paired), the
    references; then ALL and wins / mean / median / test over proteins. rows: protein, seed, cap, r2_test,
    r2_gvamp_same_run, delta_vs_gvamp [, r2_test_stage1 = the same cap with context train]."""
    f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    sgn = lambda v: "-" if v is None else f"{v:+.3f}"  # noqa: E731
    pm = lambda m, sd: f3(m) + ("" if sd is None else f" ± {sd:.3f}")  # noqa: E731
    pms = lambda m, sd: sgn(m) + ("" if sd is None else f" ± {sd:.3f}")  # noqa: E731
    stage1 = any(r.get("r2_test_stage1") is not None for r in rows)
    refcols = [k for k in ("xgb_8m", "gvamp_8m", "dl_published") if any(k in v for v in ref.values())]
    print(title + ", vs gVAMP of the same runs (paired)" + (" and the references (5-split means)" if refcols else "") + ":")
    print(f"    {'protein':<12}{'Kumo':>15}  {'caps chosen':<22}" + (f"{'ctx train':>10}{'gain':>8}" if stage1 else "")
          + f"{'gVAMP':>7}{'Kumo-gVAMP':>16}{'better':>7}" + "".join(f"{k:>14}{'Kumo-ref':>9}" for k in refcols))
    diffs = {k: [] for k in ["gvamp"] + refcols}
    kumo_means, gvamp_means, s1_means, ref_means = [], [], [], {k: [] for k in refcols}
    for p in prots:
        pr = [r for r in rows if r["protein"] == p]
        if not pr:
            continue
        k = stats([r["r2_test"] for r in pr])
        g = stats([r["r2_gvamp_same_run"] for r in pr])
        d = stats([r["delta_vs_gvamp"] for r in pr])
        n_better = sum(1 for r in pr if r["delta_vs_gvamp"] is not None and r["delta_vs_gvamp"] > 0)
        chosen = {}
        for r in pr:
            chosen[r["cap"]] = chosen.get(r["cap"], 0) + 1
        ch = " ".join(f"{c}x{n}" for c, n in sorted(chosen.items()))
        line = f"    {p:<12}{pm(k['mean'], k['sd']):>15}  {ch:<22}"
        if stage1:   # paired: only the splits that have both runs
            both = [(r["r2_test"], r["r2_test_stage1"]) for r in pr
                    if r.get("r2_test_stage1") is not None and r["r2_test"] is not None]
            s1 = st.mean(b for _, b in both) if both else None
            k1 = st.mean(a for a, _ in both) if both else None
            line += f"{f3(s1):>10}{sgn(None if s1 is None else k1 - s1):>8}"
            if s1 is not None:
                s1_means.append((k1, s1))
        line += f"{f3(g['mean']):>7}{pms(d['mean'], d['sd']):>16}{f'{n_better}/{len(pr)}':>7}"
        kumo_means.append(k["mean"])
        if g["mean"] is not None:
            gvamp_means.append(g["mean"])
            diffs["gvamp"].append(k["mean"] - g["mean"])
        rv = ref.get(p.lower(), {})
        for col in refcols:
            x = rv.get(col)
            line += f"{f3(x):>14}{sgn(None if x is None else k['mean'] - x):>9}"
            if x is not None:
                diffs[col].append(k["mean"] - x)
                ref_means[col].append(x)
        print(line)
    n = len(kumo_means)
    line = f"    {'ALL (' + str(n) + ')':<12}{f3(st.mean(kumo_means)):>15}  {'':<22}"
    if stage1:
        line += (f"{f3(st.mean(x for _, x in s1_means)):>10}{sgn(st.mean(k_ - x for k_, x in s1_means)):>8}" if s1_means
                 else f"{'-':>10}{'-':>8}")
    line += f"{f3(st.mean(gvamp_means) if gvamp_means else None):>7}"
    line += f"{sgn(st.mean(diffs['gvamp']) if diffs['gvamp'] else None):>16}{'':>7}"
    for col in refcols:
        line += f"{f3(st.mean(ref_means[col]) if ref_means[col] else None):>14}"
        line += f"{sgn(st.mean(diffs[col]) if diffs[col] else None):>9}"
    print(line)
    for col, what in [("gvamp", "gVAMP (same runs)")] + [(c, c) for c in refcols]:
        ds = diffs[col]
        if len(ds) < 2:
            continue
        pv, how = paired_test(ds)
        print(f"    Kumo vs {what}: better for {sum(x > 0 for x in ds)}/{len(ds)} proteins, mean {st.mean(ds):+.4f}, "
              f"median {st.median(ds):+.4f}" + ("" if pv is None else f", {how} over proteins p = {pv:.2g}"))
    if refcols:
        seeds = sorted({r["seed"] for r in rows}, key=seed_key)
        print(f"    (references: 5-split means; Kumo: mean over seeds {','.join(str(x) for x in seeds)}. Same splits only "
              "if these are the gVAMP seeds 1-5)")


def plot_vs_reference(rows, ref, col, path, note):
    """Kumo vs one reference column (e.g. xgb_8m), one point per protein: scatter against the diagonal, and the
    sorted per-protein difference (error bars: ±1 SE of Kumo's mean over seeds; the reference has no per-seed values)."""
    pts = []
    for p in sorted({r["protein"] for r in rows}):
        k = stats([r["r2_test"] for r in rows if r["protein"] == p])
        x = ref.get(p.lower(), {}).get(col)
        if k["mean"] is None or x is None:
            continue
        se = k["se"] or 0.0
        pts.append(dict(p=p, k=k["mean"], se=se, x=x, d=k["mean"] - x))
    if len(pts) < 2:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    blue, ink, ink2, muted, grid = "#2a78d6", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
    name = {"xgb_8m": "XGBoost 8M", "gvamp_8m": "gVAMP 8M", "dl_published": "published DL"}.get(col, col)
    with plt.rc_context({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.titlecolor": ink, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                         "axes.titlelocation": "left"}):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, max(5.5, 0.19 * len(pts) + 1.5)),
                                     gridspec_kw=dict(width_ratios=[1, 1], wspace=0.3))
        lo = max(0.0, min(min(q["x"] for q in pts), min(q["k"] for q in pts)) - 0.05)
        hi = min(1.0, max(max(q["x"] for q in pts), max(q["k"] for q in pts)) + 0.03)
        a1.plot([lo, hi], [lo, hi], color=muted, lw=1, ls=(0, (4, 3)), zorder=1)
        a1.errorbar([q["x"] for q in pts], [q["k"] for q in pts], yerr=[q["se"] for q in pts], fmt="none", ecolor=blue,
                    elinewidth=1, alpha=0.6, zorder=2)
        a1.scatter([q["x"] for q in pts], [q["k"] for q in pts], s=34, color=blue, edgecolor="white", linewidth=1.2, zorder=3)
        for q in sorted(pts, key=lambda q: -abs(q["d"]))[:3]:
            a1.annotate(q["p"].upper(), (q["x"], q["k"]), xytext=(-8, 6), textcoords="offset points", ha="right",
                        fontsize=8, color=ink2)
        a1.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=f"{name} (test R², reference)", ylabel="Kumo (test R², mean over seeds)")
        a1.grid(color=grid, lw=0.8)
        a1.set_axisbelow(True)
        n_pos = sum(q["d"] > 0 for q in pts)
        a1.set_title(f"Kumo vs {name}, one point per protein")
        qs = sorted(pts, key=lambda q: q["d"])
        ys = list(range(len(qs)))
        mean_d = st.mean(q["d"] for q in pts)
        a2.axvline(0, color=muted, lw=1, zorder=1)
        a2.axvline(mean_d, color=blue, lw=1, ls=(0, (4, 3)), alpha=0.7, zorder=1)
        a2.errorbar([q["d"] for q in qs], ys, xerr=[q["se"] for q in qs], fmt="none", ecolor=blue, elinewidth=1,
                    alpha=0.6, zorder=2)
        a2.scatter([q["d"] for q in qs], ys, s=30, color=blue, edgecolor="white", linewidth=1.2, zorder=3)
        a2.set_yticks(ys, [q["p"].upper() for q in qs], fontsize=7.5)
        a2.set_ylim(-0.8, len(qs) - 0.2)
        a2.set_xlabel(f"Kumo − {name} (test R²)")
        a2.grid(axis="x", color=grid, lw=0.8)
        a2.set_axisbelow(True)
        a2.tick_params(axis="y", length=0)
        from matplotlib.transforms import blended_transform_factory
        a2.text(mean_d, 0.01, f" mean {mean_d:+.3f}", color=blue, fontsize=8, va="bottom",
                transform=blended_transform_factory(a2.transData, a2.transAxes))
        a2.set_title(f"Kumo − {name}: higher for {n_pos}/{len(pts)} proteins")
        for ax, sides in ((a1, ("top", "right")), (a2, ("top", "right", "left"))):
            for sd in sides:
                ax.spines[sd].set_visible(False)
        fig.text(0.07, 0.01, note + f" Error bars: ±1 SE of Kumo's mean over seeds ({name}: 5-split means, no per-split "
                 "values, so differences are not paired).", fontsize=7.5, color=ink2, va="bottom", wrap=True)
        fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.14)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
    return path


def split_comparison(rows, sref, root, stem, note, no_plot):
    """Paired per-split comparison with XGB 8M (if per-split values exist) + its 6-panel plot."""
    pairs = paired_split_report(rows, sref, "xgb_8m", "XGBoost 8M")
    if pairs and not no_plot:
        png = plot_by_split(pairs, "XGBoost 8M", root / f"{stem}_vs_xgb_by_split.png", note)
        if png:
            print(f"         {png}")
    if pairs:
        write_tsv(root / f"{stem}_vs_xgb_by_split.tsv", pairs)
        print(f"         {root / f'{stem}_vs_xgb_by_split.tsv'}  (per protein x split: Kumo, XGBoost 8M, difference)")


def write_chosen(rows, path):
    """For submit.sh --final: the cap chosen on validation per protein x seed of a sweep job (all caps finished)."""
    if not rows or any(r["r2_kumo_val"] is None for r in rows):
        sys.exit("ERROR: this job has no validation predictions; the sweep must run with CONTEXT=train")
    settings = {(r["tag"], r["cov_mode"], r["size"], r["estimators_setting"], r["context"], r["keep_top_snps"]) for r in rows}
    if len(settings) > 1:
        sys.exit(f"ERROR: this job mixes settings {sorted(settings, key=str)}")
    caps = sorted({r["cap"] for r in rows})
    if len(caps) < 2:
        sys.exit(f"ERROR: this job ran only cap(s) {caps}: nothing to choose")
    picked = pick_on_val(rows)
    done = {k: v for k, v in picked.items() if sorted(v[1]) == caps}
    todo = sorted({(r["protein"], r["seed"]) for r in rows} - set(done), key=lambda k: (k[0], seed_key(k[1])))
    with open(path, "w") as fh:
        fh.write("protein\tseed\tcap\tr2_val\tr2_test_context_train\tcaps_tried\n")
        for (p, sd), (c, ok) in sorted(done.items(), key=lambda kv: (kv[0][0], seed_key(kv[0][1]))):
            fh.write(f"{p}\t{'-' if sd is None else sd}\t{c}\t{ok[c]['r2_kumo_val']:.6f}\t{ok[c]['r2_kumo']:.6f}\t"
                     f"{','.join(str(x) for x in sorted(ok))}\n")
    print(f"cap chosen on validation for {len(done)} protein x seed (caps {caps}) -> {path}")
    if todo:
        print("not every cap finished for (left out): " + ", ".join(f"{p} seed {sd}" for p, sd in todo))


def final_report(rows, all_runs, root, label, ref, no_plot=False, sref=None):
    """Runs of submit.sh --final: per protein x seed the val-chosen cap, context train+val. Compared with the same cap
    at context train (the sweep), gVAMP of the same runs and the references."""
    stage1 = {}
    for m in all_runs:
        if m["_job"] in {r["final_of"] for r in rows} and m.get("protein"):
            r1 = run_row(m, "test", m["protein"])
            stage1[(r1["protein"], r1["seed"], r1["cap"])] = r1["r2_kumo"]
    latest = {}
    for r in sorted(rows, key=lambda r: r["run"]):
        latest[(r["protein"], r["seed"])] = r
    out = []
    for (p, sd), r in sorted(latest.items(), key=lambda kv: (kv[0][0], seed_key(kv[0][1]))):
        out.append(dict(protein=p, seed=sd, cap=r["cap"], r2_test=r["r2_kumo"], r2_test_stage1=stage1.get((p, sd, r["cap"])),
                        r2_gvamp_same_run=r["r2_gvamp"],
                        delta_vs_gvamp=None if r["r2_gvamp"] is None or r["r2_kumo"] is None else r["r2_kumo"] - r["r2_gvamp"],
                        context=r["context"], selected_in_job=r["final_of"]))
    prots = sorted({r["protein"] for r in out})
    jobs = sorted({r["final_of"] for r in rows})
    rule = ", ".join(sorted({r["final_rule"] for r in rows}))
    how = (f"cap chosen on validation in sweep job {','.join(jobs)}" if rule == "chosen on validation"
           else f"cap {rule} for every protein (compared with the same cap in sweep job {','.join(jobs)})")
    print(f"\nFINAL: {how}, predicted with context {','.join(sorted({r['context'] for r in rows}))} | "
          f"{len(prots)} protein(s), {len(out)} run(s)")
    print_comparison(out, prots, ref, "  test R2 (ctx train = the same cap with context train, from the sweep; "
                     "gain = what the 2,000 val people add to the context)")
    write_tsv(root / f"summary_{label}_final.tsv", out)
    print(f"\nwritten: {root / f'summary_{label}_final.tsv'}  (per protein x seed)")
    if not no_plot and ref:
        png = plot_vs_reference(out, ref, "xgb_8m", root / f"summary_{label}_final_vs_xgb.png",
                                f"Kumo: {how}, context train+val.")
        if png:
            print(f"         {png}")
    if sref:
        print()
        split_comparison(out, sref, root, f"summary_{label}_final",
                         f"Kumo: {how}, context train+val.",
                         no_plot)


def plot_sweep(name, cur, path, split):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("plot skipped: matplotlib is not installed in the venv (bash setup_env.sh installs it)")
        return False
    prots, caps, per, alls, seeds = cur
    panels = prots + ["Average"]
    ncol = min(3, len(panels))
    nrow = math.ceil(len(panels) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.1 * nrow + 0.9), squeeze=False)
    multi = len(seeds) > 1
    for ax, p in zip(axes.flat, panels):
        for key, lab, color, marker in METHODS:
            pts = []
            for c in caps:
                r = alls[c] if p == "Average" else per.get((p, c))
                b = bars(r, key) if r else None
                if b is not None:
                    pts.append((c, b))
            if not pts:
                continue
            main = key == "r2_kumo"
            ax.errorbar([c for c, _ in pts], [b[0] for _, b in pts],
                        yerr=[[b[0] - b[1] for _, b in pts], [b[2] - b[0] for _, b in pts]],
                        fmt=marker, color=color, ms=4.5 if main else 3.5, mfc=color if main else "white",
                        lw=1.6 if main else 1.0, ls="-" if key != "r2_cov_only" else "--", capsize=2, label=lab,
                        zorder=3 if main else 2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(caps)
        ax.set_xticklabels([str(c) for c in caps], fontsize=7.5)
        ax.minorticks_off()
        if caps[0] <= 500 <= caps[-1]:
            ax.axvline(500, color="#bbbbbb", lw=0.8, ls=":")
        ax.grid(color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(p if p != "Average" else f"Average over {len(prots)} proteins", fontsize=9.5,
                     fontweight="bold" if p == "Average" else "normal")
        ax.set_xlabel("SNP columns (cap)", fontsize=8)
        ax.set_ylabel(f"{split} R²", fontsize=8)
        ax.tick_params(axis="y", labelsize=7.5)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1 - 0.45 / fig.get_figheight()))
    fig.suptitle(f"{name}: {split} R² against the number of SNP columns", fontsize=10, y=1 - 0.08 / fig.get_figheight(),
                 va="top")
    note = ("bars: ± 1 SD over seeds " + ",".join(str(x) for x in seeds)) if multi else "bars: bootstrap 95% CI (one seed)"
    if caps[0] <= 500 <= caps[-1]:
        note += "; dotted line: above 500 model columns Kumo gives each ensemble member a random 500-column subset"
    fig.text(0.5, 0.1 / fig.get_figheight(), note, ha="center", va="bottom", fontsize=7.5, color="#444444")
    fig.tight_layout(rect=(0, 0.45 / fig.get_figheight(), 1, 1 - 0.6 / fig.get_figheight()))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--job", help="SLURM array job id (default: the most recent job)")
    ap.add_argument("--all", action="store_true", help="all runs; per dataset+settings keep the most recent")
    ap.add_argument("--tag", help="only datasets of this TAG (<protein>_<TAG>[_n<cap>][_seed<N>])")
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--write-chosen", metavar="FILE", help="(used by submit.sh --final) write the cap chosen on validation "
                    "per protein x seed of this sweep job to FILE and stop")
    ap.add_argument("--reference-splits", default=str(HERE / "references_splits_34.tsv"),
                    help="TSV with protein, seed and per-split reference R2 (default: references_splits_34.tsv: XGB 8M "
                         "per split) for the paired per-split comparison")
    ap.add_argument("--reference", default=str(HERE / "references_34.tsv"),
                    help="TSV with a 'protein' column and reference R2 columns (default: references_34.tsv)")
    a = ap.parse_args()
    root = Path(a.results_dir)

    runs = []
    for f in root.glob("*/*/metrics.json"):
        try:
            m = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            continue
        if a.split not in m.get("metrics", {}):
            continue
        if a.tag and not re.search(rf"_{re.escape(a.tag)}(_n\d+)?(_seed\w+)?$", m["dataset"]):
            continue
        m["_mtime"], m["_job"], m["_path"] = f.stat().st_mtime, job_of(m), f.parent
        runs.append(m)
    if not runs:
        sys.exit(f"no results found under {root}" + (f" for tag {a.tag}" if a.tag else ""))

    with_job = [m for m in runs if m["_job"]]
    if not a.all and not a.job and not with_job:
        print("no run has a SLURM job id -> showing all runs (--all)")
        a.all = True
    if a.all:
        label = "all" + (f"_{a.tag}" if a.tag else "")
        latest = {}
        for m in sorted(runs, key=lambda m: m["_mtime"]):
            latest[(m["dataset"], m.get("cov_mode", "none"), m["size"], str(m.get("num_estimators_setting", m["num_estimators"])),
                    tuple(m.get("context", [])), bool(m.get("no_snps")))] = m
        sel = list(latest.values())
        print(f"{len(sel)} runs (most recent per dataset + settings) out of {len(runs)}")
    else:
        job = a.job or max(with_job, key=lambda m: m["_mtime"])["_job"]
        sel = [m for m in runs if m["_job"] == str(job)]
        if not sel:
            sys.exit(f"no results for job {job}; jobs found: {sorted({m['_job'] for m in runs if m['_job']})}")
        label = f"job{job}"
        print(f"job {job}: {len(sel)} finished run(s)" + ("" if a.job else "   (most recent job; --job N or --all for others)"))
        def array_job(m):   # the array job whose task this run is (a rerun: the job it replaces)
            sl = m.get("env", {}).get("slurm", {}) or {}
            return str(m.get("rerun_of_job") or sl.get("SLURM_ARRAY_JOB_ID") or "")
        done_tasks = {(array_job(m), str((m.get("env", {}).get("slurm", {}) or {}).get("SLURM_ARRAY_TASK_ID")))
                      for m in sel}
        group_file = HERE / "logs" / f"jobgroup_{job}.txt"
        group = [l.strip() for l in open(group_file) if l.strip()] if group_file.exists() else [str(job)]
        logs_ = [p for j in group for p in sorted((HERE / "logs").glob(f"kumo_{j}_*.out"),
                                                    key=lambda p: int(p.stem.split("_")[-1]))]
        n_unfinished = 0
        for p in logs_:
            jj, task = p.stem.split("_")[-2], p.stem.split("_")[-1]
            if (jj, task) in done_tasks:
                continue
            n_unfinished += 1
            if n_unfinished == 51:
                print("  ... (more unfinished tasks not listed)")
            if n_unfinished > 50:
                continue
            what = next((l.split("|")[1].strip() for l in open(p) if l.startswith("job ") and "|" in l), "?")
            err = p.with_suffix(".err")
            last = [l.strip() for l in (open(err).readlines() if err.exists() else []) if l.strip()]
            print(f"  NOT FINISHED: task {task}{'' if len(group) == 1 else f' of job {jj}'} ({what}) "
                  f"{('-> ' + last[-1][:150]) if last else '(still running?)'}")

    # ---- one row per run
    base = lambda d: re.sub(r"(_n\d+)?(_seed\w+)?$", "", d)  # noqa: E731
    old = strip_tag(sorted({base(m["dataset"]) for m in sel if not m.get("protein")}), a.tag)
    rows = [run_row(m, a.split, m.get("protein") or old[base(m["dataset"])]) for m in sel]
    rows.sort(key=lambda r: (r["protein"], r["cap"] or 0, seed_key(r["seed"])))
    if a.write_chosen:
        write_chosen(rows, a.write_chosen)
        return
    if any(r["final_of"] for r in rows):
        write_tsv(root / f"summary_{label}.tsv", rows)
        print(f"\nwritten: {root / f'summary_{label}.tsv'}  (one row per run)")
        final_report(rows, runs, root, label, read_reference(a.reference), a.no_plot,
                     read_split_reference(a.reference_splits))
        return
    caps_per = {}
    for r in rows:
        caps_per.setdefault((r["protein"], r["family_base"], r["cov_mode"], r["size"], r["estimators_setting"]), set()).add(r["cap"])
    if any(len(c) > 1 for c in caps_per.values()):
        write_tsv(root / f"summary_{label}.tsv", rows)
        print(f"\nwritten: {root / f'summary_{label}.tsv'}  (one row per run: protein x cap x seed)")
        sweep_report(rows, root, label, a.split, a.no_plot, read_reference(a.reference),
                     read_split_reference(a.reference_splits))
        return
    groups = {}
    for r in rows:
        groups.setdefault((r["protein"], r["family"], r["cov_mode"], r["size"], r["estimators"]), []).append(r)
    clash = {p for p in {k[0] for k in groups} if sum(k[0] == p for k in groups) > 1}
    for k, g in groups.items():
        for r in g:
            r["label"] = r["protein"] if k[0] not in clash else f"{k[0]} ({k[1]}, {k[2]}, E{k[4]})"
    dup = [k for k, g in groups.items() if len({r["seed"] for r in g}) < len(g)]
    if dup:
        print(f"NOTE: {len(dup)} protein(s) have two runs for the same seed; the most recent is kept")
        for k in dup:
            seen = {}
            for r in sorted(groups[k], key=lambda r: r["run"]):
                seen[r["seed"]] = r
            groups[k] = list(seen.values())
    prot_rows = [aggregate(g) for g in groups.values()]
    prot_rows.sort(key=lambda r: -(r["r2_kumo_mean"] if r["r2_kumo_mean"] is not None else -9))
    all_row = average_row(prot_rows)
    seeds = all_row["seeds"]

    # ---- print
    f3 = lambda v: "  NA " if v is None else f"{v:.3f}"  # noqa: E731
    pm = lambda r, k: f"{f3(r[k + '_mean'])} ± {f3(r[k + '_sd'])}" if r[k + "_sd"] is not None else f"{f3(r[k + '_mean'])}        "  # noqa: E731
    pmd = lambda r: "NA" if r["delta_mean"] is None else f"{r['delta_mean']:+.3f}" + (  # noqa: E731
        f" ± {r['delta_sd']:.3f}" if r["delta_sd"] is not None else "")
    has_cov = any(r["r2_cov_only_mean"] is not None for r in prot_rows)
    n_seeds = all_row["n_seeds"]
    if n_seeds > 1:
        print(f"\n{len(prot_rows)} protein(s) x seeds {seeds}  |  {a.split} R2, mean ± SD over seeds")
    elif n_seeds == 0:
        print(f"\n{len(prot_rows)} protein(s) with different seed sets  |  {a.split} R2, mean ± SD over each protein's seeds")
    else:
        print(f"\n{len(prot_rows)} protein(s), one split{'' if seeds == '-' else f' (seed {seeds})'}  |  {a.split} R2; "
              "sig +/- = paired bootstrap 95% CI of "
              "Kumo - ridge excludes 0")
    w = min(48, max([16] + [len(r["protein"]) for r in prot_rows]))
    print(f"{'protein':<{w}} {'seeds':>5} {'SNP cols':>9}  {'Kumo':<15} {'ridge':<15} " + (f"{'cov only':<15} " if has_cov else "")
          + f"{'Kumo - ridge':<16} {'Kumo>ridge':>10}")
    for r in prot_rows + [all_row]:
        if r is all_row:
            print("-" * (82 + w + 16 * has_cov))
        cols = (f"{r['n_snp_columns_min']}" if r["n_snp_columns_min"] == r["n_snp_columns_max"]
                else f"{r['n_snp_columns_min']}-{r['n_snp_columns_max']}")
        name = r["protein"] if r is not all_row else f"ALL ({r['_n_proteins']})"
        nse = r["n_seeds"] if r is not all_row or n_seeds else "-"
        better = f"{r['kumo_better_seeds']}/{r['n_seeds']}" if r["kumo_better_seeds"] is not None else "-"
        if r is all_row and n_seeds == 1:
            better = f"{sum(1 for x in rows if x['delta_lo'] is not None and x['delta_lo'] > 0)}/{len(prot_rows)} sig +"
        if r is not all_row and r["n_seeds"] == 1 and r.get("_bars", {}).get("delta", (None,))[0] is not None:
            lo, hi = r["_bars"]["delta"]
            better = "sig +" if lo > 0 else ("sig -" if hi < 0 else "n.s.")
        print(f"{name[:w]:<{w}} {nse:>5} {cols:>9}  {pm(r, 'r2_kumo'):<15} {pm(r, 'r2_ridge'):<15} "
              + (f"{pm(r, 'r2_cov_only'):<15} " if has_cov else "") + f"{pmd(r):<16} {better:>10}")
    if not all_row["_by_seed_ok"]:
        print("ALL = mean of the proteins' means (no seed set is shared by all proteins, so no SD over seeds)")
    elif all_row["_n_proteins"] < all_row["_n_all"]:
        print(f"ALL uses the {all_row['_n_proteins']} of {all_row['_n_all']} proteins that have every seed ({seeds})")
    if n_seeds > 1:
        ps = all_row["_per_seed"]["r2_kumo"]
        pr = all_row["_per_seed"]["r2_ridge"]
        print("mean over proteins per seed (Kumo / ridge): " + " | ".join(
            f"seed {s}: {f3(ps[s])} / {f3(pr.get(s))}" for s in ps))
        print("ALL ± is the SD over seeds of these per-seed averages")
    elif len(rows) > 1:
        wins = sum(1 for r in rows if r["delta_lo"] is not None and r["delta_lo"] > 0)
        losses = sum(1 for r in rows if r["delta_hi"] is not None and r["delta_hi"] < 0)
        n_ci = sum(1 for r in rows if r["delta_lo"] is not None)
        if n_ci:
            print(f"Kumo significantly better than ridge (paired bootstrap 95% CI > 0): {wins} / {n_ci}; worse: {losses} / {n_ci}")
    modes = sorted({r["cov_mode"] for r in rows})
    if len(modes) > 1 or clash:
        print(f"NOTE: this mixes settings ({', '.join(modes)}; datasets {sorted({r['family'] for r in rows})}); "
              "ALL averages over all of them -- filter with --job / --tag")

    # ---- write
    write_tsv(root / f"summary_{label}.tsv", [{k: v for k, v in r.items() if k != "label"} for r in rows])
    write_tsv(root / f"summary_{label}_proteins.tsv",
              [{k: v for k, v in r.items() if not k.startswith("_")} for r in prot_rows + [all_row]])
    print(f"\nwritten: {root / f'summary_{label}.tsv'}  (one row per run: protein x seed)")
    print(f"         {root / f'summary_{label}_proteins.tsv'}  (per protein over seeds + ALL)")
    if not a.no_plot and len(prot_rows) > 150:
        print(f"(no per-protein plot for {len(prot_rows)} proteins; the table above and the .tsv files have everything)")
    elif not a.no_plot:
        m0 = sel[0]
        title = (f"Kumo Tabular {m0['size']}, {m0['num_estimators']} estimators, cov-mode {','.join(modes)} — "
                 f"{a.split} R², {len(prot_rows)} proteins, " + ("one split" if seeds == "-" else f"seeds {seeds}"))
        if len(modes) > 1 or clash:
            title = f"Kumo Tabular — {a.split} R², {len(prot_rows)} rows of mixed settings (see the table)"
        out = plot(prot_rows, all_row, root / f"summary_{label}.png", title)
        if out:
            print(f"         {out}")


if __name__ == "__main__":
    main()
