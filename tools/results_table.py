#!/usr/bin/env python3
"""Collect the results of a run into one table.

    bash run.sh <config.sh> --results          # the usual way: run.sh passes the folders of the run
    python tools/results_table.py --storage <STORAGE_DIR> [--run-name <run>] [--kumo <results folder>]

One row per trait and selection budget: the size of the selection and the prediction accuracy (R2 in the test
people) of Stage 1, Stage 2 and XGBoost. Results of the Kumo step, if there are any, are listed below the table.
Everything is read from the files the steps wrote; nothing is recomputed. "NA" marks a step that has not
finished.

All columns are the usual R2, 1 - SSE / SST. The solver log gives 1 - SSE / (n s^2), with s^2 the sample variance
of the phenotype (divisor n - 1), for the estimate and iteration with the best validation R2; the table converts
such a value v to 1 - n / (n - 1) * (1 - v), as the manuscript does, with n the number of test people. XGBoost and
Kumo report the usual R2 themselves.

Every budget of the config gets its own row. With several budgets, a star marks, for Stage 2 and for XGBoost
separately, the budget with the higher R2 in the validation people: that row is the result of the method, the
choice being made without the test people.

The file written with --out holds, after the columns of the table, the solver's own values
(stage1_solver_r2, stage2_solver_r2), the validation R2 behind the choice (stage2_val_r2, xgboost_val_r2) and the
choice itself (stage2_chosen, xgboost_chosen).

The demo adds three things (demo/run_demo.sh): --truth counts the planted variants that lie in the
selected regions, --signal gives the accuracy of the planted signal itself (the most any model can reach), and
--expected compares the table with a reference run.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

BEST = re.compile(r"Best validation R2 = ([\d.e+-]+) at iteration (\d+) using (\S+)\s*\nCorresponding test R2 = ([\d.e+-]+)")
XGB_VAL = re.compile(r"^Best validation R2: ([\d.eE+-]+)", re.MULTILINE)
R2_COLUMNS = ["stage1_test_r2", "stage2_test_r2", "xgboost_test_r2"]
EXTRA_COLUMNS = ["stage1_solver_r2", "stage2_solver_r2", "stage2_val_r2", "xgboost_val_r2", "stage2_chosen", "xgboost_chosen"]
COUNT_COLUMNS = ["regions", "reduced_variants", "dense_variants", "planted", "planted_selected"]


def solver_r2(logs):
    """(validation R2, test R2) at the best validation iteration of a gVAMP log, as the solver prints them;
    None if there is no finished fit."""
    for log in sorted(logs):
        m = BEST.search(log.read_text(errors="replace"))
        if m:
            return float(m[1]), float(m[4])
    return None


def usual_r2(v, n):
    """The solver's 1 - SSE / (n s^2) -> 1 - SSE / SST (n people; n unknown: unchanged)."""
    return v if not n or n < 2 else 1.0 - n / (n - 1.0) * (1.0 - v)


def n_people(phen_dir: Path, trait: str, split: str):
    """Number of people of a split, from the phenotype file the pipeline wrote for it; None if it is not there."""
    files = sorted(phen_dir.glob(f"{trait}_*_{split}.phen")) if phen_dir.is_dir() else []
    if not files:
        return None
    with open(files[0]) as fh:
        return sum(1 for line in fh if line.strip())


def fmt(v):
    return "NA" if v is None else f"{v:.4f}"


def kumo_results(folder: Path, traits):
    """trait -> (test R2 of the newest run, data set name) from the result folders of the Kumo step."""
    out = {}
    for trait in traits:
        runs = sorted(folder.glob(f"{trait}_*/*/metrics.json"), key=lambda p: p.parent.name)
        if runs:
            m = json.loads(runs[-1].read_text())
            out[trait] = (m["metrics"]["test"]["kumo_mean"]["r2"], runs[-1].parent.parent.name)
    return out


def ceiling(signal_file, phen_dir, storage, traits):
    """trait -> R2 of the planted signal against the phenotype in the test people (demo only)."""
    ids = sorted(Path(storage).glob("global_data/*/*/seed*_test.ids"))
    if not ids:
        return {}
    test = [line.split()[1] for line in open(ids[0]) if line.strip()]
    with open(signal_file) as fh:
        signal = {r["IID"]: r for r in csv.DictReader(fh, delimiter="\t")}
    out = {}
    for trait in traits:
        phen_file = Path(phen_dir) / f"{trait}.phen"
        if not phen_file.is_file() or trait not in next(iter(signal.values()), {}):
            continue
        phen = {line.split()[1]: float(line.split()[2]) for line in open(phen_file)}
        y = [phen[i] for i in test]
        s = [float(signal[i][trait]) for i in test]
        mean = sum(y) / len(y)
        out[trait] = f"{1 - sum((a - b) ** 2 for a, b in zip(y, s)) / sum((a - mean) ** 2 for a in y):.4f}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storage", required=True, help="STORAGE_DIR of the run")
    ap.add_argument("--run-name", default=None, help="run name (default: the only run in the storage folder)")
    ap.add_argument("--xgboost", default=None, help="results folder of XGBoost (default: <storage>/xgboost/<run>)")
    ap.add_argument("--kumo", default=None, help="results folder of the Kumo step (RESULTS_DIR of its config)")
    ap.add_argument("--out", default=None, help="write the table to this file (tab-separated)")
    ap.add_argument("--traits", default=None, help="trait names in the order to list them, comma-separated")
    ap.add_argument("--truth", default=None, help="demo: table of the planted variants")
    ap.add_argument("--signal", default=None, help="demo: table of the planted signal of every person")
    ap.add_argument("--phen", default=None, help="demo: folder of the phenotype files (with --signal)")
    ap.add_argument("--expected", default=None, help="demo: reference table to compare with")
    ap.add_argument("--tolerance", type=float, default=0.05, help="allowed difference in R2 from the reference")
    ap.add_argument("--write-expected", action="store_true", help="demo: store this run as the reference")
    args = ap.parse_args()

    runs = Path(args.storage) / "runs"
    if args.run_name:
        run = args.run_name
    else:
        found = sorted(runs.glob("*_data"))
        if len(found) != 1:
            sys.exit(f"ERROR: {len(found)} runs in {runs}: name one with --run-name")
        run = found[0].name[: -len("_data")]
    data, logs = runs / f"{run}_data", runs / f"{run}_logs"
    if not logs.is_dir():
        sys.exit(f"ERROR: no run '{run}' in {runs}")
    xgb_dir = Path(args.xgboost) if args.xgboost else Path(args.storage) / "xgboost" / run

    planted = {}
    if args.truth:
        with open(args.truth) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                planted.setdefault(row["trait"], set()).add(row["variant"])

    rows = []
    traits = sorted(p.name for p in logs.iterdir() if p.is_dir())
    if args.traits:                                  # the order of the config; anything else found comes after
        order = [t for t in args.traits.split(",") if t in traits]
        traits = order + [t for t in traits if t not in order]
    best = ceiling(args.signal, args.phen, args.storage, traits) if args.signal and args.phen else {}
    r2_columns = R2_COLUMNS + (["ceiling_test_r2"] if args.signal else [])
    unconverted = []
    for trait in traits:
        inter = data / trait / "intermediates"
        stage_logs = sorted((logs / trait).glob("x1_hat_*_gvamp_output.log"))
        n_test, n_val = n_people(data / "phen", trait, "test"), n_people(data / "phen", trait, "val")
        if n_test is None or n_val is None:
            unconverted.append(trait)
        fit1 = solver_r2(p for p in stage_logs if not p.name.startswith("x1_hat_x1_hat_"))
        s1 = fmt(usual_r2(fit1[1], n_test)) if fit1 else "NA"
        s1_solver = fmt(fit1[1]) if fit1 else "NA"
        first_row = len(rows)
        tables = sorted(inter.glob("*_mask.txt.selection.tsv")) if inter.is_dir() else []
        thresholds = sorted({re.search(r"_thr([0-9p]+)_mask\.txt\.selection\.tsv$", p.name)[1] for p in tables},
                            key=lambda t: -float(t.replace("p", ".")))          # smallest budget first
        if not thresholds:
            rows.append(dict(trait=trait, budget_percent="NA", regions="NA", reduced_variants="NA", dense_variants="NA",
                             planted=len(planted.get(trait, ())), planted_selected="NA", stage1_test_r2=s1,
                             stage2_test_r2="NA", xgboost_test_r2="NA", ceiling_test_r2=best.get(trait, "NA"),
                             stage1_solver_r2=s1_solver, stage2_solver_r2="NA", stage2_val_r2="NA",
                             xgboost_val_r2="NA", stage2_chosen="NA", xgboost_chosen="NA"))
        for thr in thresholds:                       # "0p95" = threshold 0.95 = budget 5%
            with open(sorted(inter.glob(f"*_thr{thr}_mask.txt.selection.tsv"))[0]) as fh:
                sel = list(csv.DictReader(fh, delimiter="\t"))
            dense, bims = set(), sorted(inter.glob(f"*_thr{thr}_mask_mapped_train.bim"))
            if bims:
                with open(bims[0]) as fh:
                    dense = {re.sub(r"_oh[012]$", "", line.split()[1]) for line in fh}
            row = {
                "trait": trait,
                "budget_percent": f"{100 * (1 - float(thr.replace('p', '.'))):g}",
                "regions": len(sel),
                "reduced_variants": int(sel[-1]["cumulative"]) if sel else 0,
                "dense_variants": len(dense) if bims else "NA",
                "planted": len(planted.get(trait, ())),
                "planted_selected": len(planted.get(trait, set()) & dense) if bims else "NA",
                "stage1_test_r2": s1,
                "stage2_test_r2": "NA",
                "xgboost_test_r2": "NA",
                "ceiling_test_r2": best.get(trait, "NA"),
                "stage1_solver_r2": s1_solver, "stage2_solver_r2": "NA", "stage2_val_r2": "NA", "xgboost_val_r2": "NA",
                "stage2_chosen": "NA", "xgboost_chosen": "NA",
            }
            fit2 = solver_r2(p for p in stage_logs if p.name.startswith("x1_hat_x1_hat_") and f"_thr{thr}_mask" in p.name)
            if fit2:
                row.update(stage2_test_r2=fmt(usual_r2(fit2[1], n_test)), stage2_solver_r2=fmt(fit2[1]),
                           stage2_val_r2=fmt(usual_r2(fit2[0], n_val)))
            metrics = xgb_dir / f"{trait}_thr{thr}_test_metrics.csv"
            if metrics.is_file():
                with open(metrics) as fh:
                    row["xgboost_test_r2"] = f"{float(next(csv.DictReader(fh, delimiter=chr(9)))['R2']):.4f}"
                xgb_log = xgb_dir / f"{trait}_thr{thr}_xgboost.log"
                m = XGB_VAL.search(xgb_log.read_text(errors="replace")) if xgb_log.is_file() else None
                if m:
                    row["xgboost_val_r2"] = f"{float(m[1]):.4f}"
            rows.append(row)
        # the budget of each method: the one with the higher validation R2 (only if every budget has a value)
        mine = rows[first_row:]
        for val, chosen in (("stage2_val_r2", "stage2_chosen"), ("xgboost_val_r2", "xgboost_chosen")):
            if mine and all(r[val] != "NA" for r in mine):
                top = max(mine, key=lambda r: float(r[val]))       # equal values: the smaller budget, listed first
                for r in mine:
                    r[chosen] = "yes" if r is top else "no"

    columns = ["trait", "budget_percent"] + COUNT_COLUMNS + r2_columns + EXTRA_COLUMNS
    several = {t for t in traits if sum(r["trait"] == t for r in rows) > 1}

    def cell(r, value, chosen):                      # the value, with a star if this budget is the chosen one
        return r[value] + ("*" if r["trait"] in several and r[chosen] == "yes" else " ")
    out = Path(args.expected) if args.write_expected else (Path(args.out) if args.out else None)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    print(f"run: {run}\n")
    plant = bool(planted)
    print(f"{'trait':<10}{'budget':>7}{'regions':>9}{'variants selected':>19}" + (f"{'planted variants':>18}" if plant else "")
          + f"{'R2 in the test people':>27}")
    print(f"{'':<10}{'':>7}{'':>9}{'reduced':>10}{'dense':>9}" + (f"{'in selection':>18}" if plant else "")
          + f"{'Stage 1':>11}{'Stage 2':>9}{'XGBoost':>10}" + (f"{'ceiling':>10}" if args.signal else ""))
    for r in rows:
        b = r["budget_percent"] + ("%" if r["budget_percent"] != "NA" else "")
        print((f"{r['trait']:<10}{b:>7}{r['regions']:>9}{r['reduced_variants']:>10}{r['dense_variants']:>9}"
              + (f"{str(r['planted_selected']) + ' of ' + str(r['planted']):>18}" if plant else "")
              + f"{r['stage1_test_r2']:>11}{cell(r, 'stage2_test_r2', 'stage2_chosen'):>10}"
              + f"{cell(r, 'xgboost_test_r2', 'xgboost_chosen'):>10}"
              + (f"{r['ceiling_test_r2']:>9}" if args.signal else "")).rstrip())
    if several and any(r["stage2_chosen"] == "yes" or r["xgboost_chosen"] == "yes" for r in rows):
        print("*: the budget with the higher R2 in the validation people, chosen for each method separately")
    if unconverted:
        print(f"note: no split phenotype files found for {', '.join(unconverted)}: its gVAMP values are the solver's own")
    if args.signal:
        print("ceiling: R2 of the planted signal itself in the test people, the most any model can reach on them")
    if args.kumo and Path(args.kumo).is_dir():
        kumo = kumo_results(Path(args.kumo), traits)
        if kumo:
            print("\nKumo, R2 in the test people (data set):")
            for trait in traits:
                if trait in kumo:
                    print(f"  {trait:<10}{kumo[trait][0]:>8.4f}   ({kumo[trait][1]})")
    if out:
        print(f"\ntable: {out}")
    if args.write_expected or not args.expected:
        return

    # ---- demo: comparison with the reference run
    if not Path(args.expected).is_file():
        sys.exit(f"ERROR: reference table not found: {args.expected}")
    with open(args.expected) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames != columns:
            sys.exit(f"ERROR: {args.expected} does not have the columns of this script")
        ref = {(r["trait"], r["budget_percent"]): r for r in reader}
    problems, notes = [], []
    for r in rows:
        e = ref.get((r["trait"], r["budget_percent"]))
        label = f"{r['trait']} at {r['budget_percent']}%"
        if e is None:
            problems.append(f"{label}: not in the reference table")
            continue
        for c in r2_columns:
            if "NA" in (r[c], e[c]):
                if r[c] != e[c]:
                    (notes if c == "xgboost_test_r2" and r[c] == "NA" else problems).append(
                        f"{label} {c}: {r[c]} here, {e[c]} in the reference" + (" (step not run)" if r[c] == "NA" else ""))
            elif abs(float(r[c]) - float(e[c])) > args.tolerance:
                problems.append(f"{label} {c}: {r[c]}, reference {e[c]}")
        for c in COUNT_COLUMNS:
            if str(r[c]) != e[c]:
                notes.append(f"{label} {c}: {r[c]}, reference {e[c]}")
    absent = set(ref) - {(r["trait"], r["budget_percent"]) for r in rows}
    problems += [f"{t} at {b}%: in the reference table, not in this run" for t, b in sorted(absent)]
    for n in notes:
        print(f"note: {n}")
    if problems:
        for p in problems:
            print(f"DIFFERENT: {p}")
        sys.exit(f"DEMO CHECK FAILED: results differ from the reference by more than {args.tolerance} in R2")
    print(f"DEMO CHECK PASSED: every R2 is within {args.tolerance} of the reference run"
          + ("" if notes else ", and all counts are identical"))


if __name__ == "__main__":
    main()
