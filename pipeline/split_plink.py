#!/usr/bin/env python3
"""
Split one or more PLINK .bed datasets into train/test/val sets using the same
individual assignment, and split corresponding .phen and .cov files.

All bed files must share the same individuals (verified via .fam).

Usage:
    # Single bed, with covariates
    python split_plink.py \
        --run-name run1 \
        --bed-prefixes /path/to/panel \
        --proteins a1bg apoe \
        --cov-file /path/to/base_covariates.cov \
        --cov-out-dir /path/to/covariates/output \
        --seed 42

    # Two bed files (880k + 8mil)
    python split_plink.py \
        --run-name run1 \
        --bed-prefixes /path/to/880k /path/to/8mil \
        --proteins a1bg apoe \
        --cov-file /path/to/base_covariates.cov \
        --cov-out-dir /path/to/covariates/output
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

# Paths come from the paths file (config/paths.env, or the file named by $GVAMP_PATHS).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "config"))
from load_paths import PATHS  # noqa: E402

import numpy as np


# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_PHEN_DIR = PATHS["PHEN_FULL_DIR"]
DEFAULT_N_TEST = 2000
DEFAULT_N_VAL = 2000
DEFAULT_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split PLINK dataset(s) into train/test/val with consistent individual assignment."
    )
    parser.add_argument("--run-name", required=True,
                        help="Name for this run (used in output filenames)")
    parser.add_argument("--bed-prefixes", nargs="+", required=True,
                        help="One or more PLINK bed prefixes (without .bed)")
    parser.add_argument("--bed-out-dir", required=True,
                        help="Output directory for split .bed/.bim/.fam files")
    parser.add_argument("--phen-dir", default=DEFAULT_PHEN_DIR,
                        help="Directory containing input .phen files")
    parser.add_argument("--phen-out-dir", required=True,
                        help="Directory for output .phen files")
    parser.add_argument("--proteins", nargs="+",
                        help="List of protein names (without .phen extension)")
    parser.add_argument("--proteins-file",
                        help="File with one protein name per line")

    # Covariates
    parser.add_argument("--cov-file",
                        help="Base covariates file to split (written by preprocess/prepare_covariates.py)")
    parser.add_argument("--cov-out-dir",
                        help="Output directory for split .cov files")

    # Split params
    parser.add_argument("--n-test", type=int, default=DEFAULT_N_TEST,
                        help=f"Number of test individuals (default: {DEFAULT_N_TEST})")
    parser.add_argument("--n-val", type=int, default=DEFAULT_N_VAL,
                        help=f"Number of validation individuals (default: {DEFAULT_N_VAL})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Random seed (default: {DEFAULT_SEED})")
    parser.add_argument("--plink2", default="plink2",
                        help="Path to plink2 binary")
    parser.add_argument("--threads", type=int, default=None,
                        help="Threads per plink2 call (default: auto from SLURM or 4)")
    parser.add_argument("--memory", type=int, default=None,
                        help="Memory in MB for plink2 (default: auto from SLURM)")
    parser.add_argument("--parallel-plink", type=int, default=None,
                        help="Max concurrent plink2 jobs (default: num bed prefixes)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plink2 commands without executing")
    parser.add_argument("--skip-bed-split", action="store_true",
                        help="Only split .phen/.cov files")
    return parser.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_slurm_cpus() -> int:
    """Get allocated CPUs from SLURM, fallback to os.cpu_count()."""
    val = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE")
    if val:
        return int(val)
    return os.cpu_count() or 4


def get_slurm_memory_mb() -> int:
    """Get allocated memory from SLURM in MB, fallback to 8000."""
    val = os.environ.get("SLURM_MEM_PER_NODE")
    if val:
        # SLURM reports in MB by default, but could have suffix
        val = val.strip().upper()
        if val.endswith("G") or val.endswith("GB"):
            return int(val.rstrip("GB")) * 1024
        return int(val.rstrip("M").rstrip("MB"))
    return 8000


def read_fam(bed_prefix: str) -> list[tuple[str, str]]:
    """Read .fam file, return list of (FID, IID)."""
    fam_path = f"{bed_prefix}.fam"
    individuals = []
    with open(fam_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            individuals.append((parts[0], parts[1]))
    print(f"  Read {len(individuals)} individuals from {fam_path}")
    return individuals


def verify_same_individuals(all_individuals: dict[str, list[tuple[str, str]]]):
    """Verify all bed files have the same individuals."""
    prefixes = list(all_individuals.keys())
    if len(prefixes) < 2:
        return
    ref_set = set(all_individuals[prefixes[0]])
    for prefix in prefixes[1:]:
        other_set = set(all_individuals[prefix])
        if ref_set != other_set:
            only_ref = ref_set - other_set
            only_other = other_set - ref_set
            print(f"ERROR: Individuals differ between {prefixes[0]} and {prefix}")
            print(f"  In {prefixes[0]} only: {len(only_ref)}")
            print(f"  In {prefix} only: {len(only_other)}")
            sys.exit(1)
    print(f"  Verified: all {len(prefixes)} bed files share the same {len(ref_set)} individuals")


def split_individuals(
    individuals: list[tuple[str, str]], n_test: int, n_val: int, seed: int
) -> dict[str, list[tuple[str, str]]]:
    """Randomly split individuals into train/test/val."""
    n_total = len(individuals)
    n_held_out = n_test + n_val
    if n_held_out >= n_total:
        print(f"ERROR: n_test ({n_test}) + n_val ({n_val}) = {n_held_out} >= n_total ({n_total})")
        sys.exit(1)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_total)

    test_idx = indices[:n_test]
    val_idx = indices[n_test:n_test + n_val]
    train_idx = indices[n_test + n_val:]

    splits = {
        "test": [individuals[i] for i in sorted(test_idx)],
        "val": [individuals[i] for i in sorted(val_idx)],
        "train": [individuals[i] for i in sorted(train_idx)],
    }
    print(f"  Split sizes — train: {len(splits['train'])}, test: {len(splits['test'])}, val: {len(splits['val'])}")
    return splits


def write_keep_files(
    splits: dict[str, list[tuple[str, str]]], out_dir: str, run_name: str
) -> dict[str, str]:
    """Write plink --keep files."""
    keep_dir = os.path.join(out_dir, "keep_files")
    os.makedirs(keep_dir, exist_ok=True)
    keep_files = {}
    for split_name, ids in splits.items():
        keep_path = os.path.join(keep_dir, f"{run_name}_{split_name}.keep")
        with open(keep_path, "w") as f:
            for fid, iid in ids:
                f.write(f"{fid}\t{iid}\n")
        keep_files[split_name] = keep_path
        print(f"  Wrote {len(ids)} IDs to {keep_path}")
    return keep_files


def write_metadata(splits: dict, out_dir: str, run_name: str):
    """Write shell-sourceable metadata file with split sizes."""
    meta_path = os.path.join(out_dir, f"{run_name}_split_meta.sh")
    with open(meta_path, "w") as f:
        f.write(f"# Auto-generated by split_plink.py\n")
        f.write(f"N_train={len(splits['train'])}\n")
        f.write(f"N_test={len(splits['test'])}\n")
        f.write(f"N_val={len(splits['val'])}\n")
        f.write(f"N_total={sum(len(v) for v in splits.values())}\n")
    print(f"  Wrote metadata to {meta_path}")
    return meta_path


def _run_single_plink2(
    bed_prefix: str, split_name: str, keep_path: str,
    bed_out_dir: str, plink2: str, threads: int, memory_mb: int,
    dry_run: bool,
) -> tuple[str, str, bool, str]:
    """Run a single plink2 --keep --make-bed. Returns (prefix, split, success, msg)."""
    basename = os.path.basename(bed_prefix)
    out_prefix = os.path.join(bed_out_dir, f"{basename}_{split_name}")
    cmd = [
        plink2,
        "--bfile", bed_prefix,
        "--keep", keep_path,
        "--make-bed",
        "--out", out_prefix,
        "--threads", str(threads),
        "--memory", str(memory_mb),
    ]
    label = f"{basename}/{split_name}"
    if dry_run:
        return (label, f"[DRY RUN] $ {' '.join(cmd)}", True, "")

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return (label, f"FAILED: {result.stderr[:500]}", False, result.stderr)
    return (label, f"Created {out_prefix}.bed/.bim/.fam", True, "")


def run_plink2_splits_parallel(
    bed_prefixes: list[str],
    keep_files: dict[str, str],
    bed_out_dir: str,
    plink2: str,
    threads_per_job: int,
    memory_mb: int,
    max_parallel: int,
    dry_run: bool,
):
    """Run all plink2 splits in parallel across bed prefixes.

    Strategy: parallelize across bed prefixes (each reads a different file),
    but run the 3 splits for each prefix sequentially so they share the OS
    page cache for that bed file.
    """
    os.makedirs(bed_out_dir, exist_ok=True)

    def _split_one_prefix(bed_prefix):
        results = []
        for split_name, keep_path in keep_files.items():
            res = _run_single_plink2(
                bed_prefix, split_name, keep_path,
                bed_out_dir, plink2, threads_per_job, memory_mb, dry_run,
            )
            results.append(res)
            if not res[2]:  # failed
                break
        return results

    # Run bed prefixes in parallel (different files = different I/O)
    with ThreadPoolExecutor(max_workers=max_parallel) as executor:
        futures = {executor.submit(_split_one_prefix, bp): bp for bp in bed_prefixes}
        any_failed = False
        for future in as_completed(futures):
            for label, msg, success, stderr in future.result():
                print(f"  {label}: {msg}")
                if not success:
                    any_failed = True

    if any_failed:
        print("ERROR: One or more plink2 splits failed")
        sys.exit(1)


def split_id_keyed_file(
    input_path: str,
    split_sets: dict[str, set[tuple[str, str]]],
    out_dir: str,
    out_template: str,
    file_label: str,
    strip_ids: bool = False,
    id_order: dict[tuple[str, str], int] | None = None,
):
    """
    Generic splitter for any FID/IID-keyed file (phen or cov).
    Uses set lookups for O(1) membership testing.
    Reads the input in a single pass, then writes each split.

    Row order: with `id_order` ((FID, IID) -> row index in the reference .fam),
    the rows of every split are written in .fam order, which is the order
    `plink2 --keep --make-bed` gives the split .bed files. Without it, rows keep
    the order of the input file, which is only correct if the input is already
    in .fam order. main() always passes it. The solver matches bed, phen and cov
    rows by line number, and with strip_ids the IDs are gone from the output, so
    a wrong order here cannot be detected downstream.

    Fails (raises) if a split does not get exactly one row per individual.
    """
    if not os.path.exists(input_path):
        print(f"  WARNING: {input_path} not found, skipping {file_label}")
        return

    os.makedirs(out_dir, exist_ok=True)

    def format_line(line: str) -> str:
        if strip_ids:
            parts = line.split(maxsplit=2)
            return parts[2] if len(parts) > 2 else ""
        return line

    # Detect header from first line
    header = None
    with open(input_path, "r") as f:
        first_line = f.readline().strip()
        parts = first_line.split()
        is_header = False
        if len(parts) >= 3:
            try:
                float(parts[2])
            except ValueError:
                is_header = True
        else:
            is_header = True

        if is_header:
            header = first_line

    # Single pass over the input: collect each split's rows, keyed by (FID, IID)
    rows: dict[str, list[tuple[tuple[str, str], str]]] = {name: [] for name in split_sets}
    with open(input_path, "r") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            # Skip header line
            if i == 0 and header:
                continue
            parts = line.split(maxsplit=2)
            key = (parts[0], parts[1])
            for split_name, id_set in split_sets.items():
                if key in id_set:
                    rows[split_name].append((key, line))
                    break  # each individual is in exactly one split

    # Every split must hold exactly one row per individual; anything else would
    # shift the rows against the bed file.
    for split_name, items in rows.items():
        n_expected = len(split_sets[split_name])
        n_unique = len({key for key, _ in items})
        if len(items) != n_expected or n_unique != n_expected:
            raise ValueError(
                f"{file_label}/{split_name}: {len(items)} rows ({n_unique} unique IDs) in "
                f"{input_path} for {n_expected} individuals; refusing to write a misaligned file"
            )
        if id_order is not None:
            unknown = sum(1 for key, _ in items if key not in id_order)
            if unknown:
                raise ValueError(f"{file_label}/{split_name}: {unknown} IDs are not in the reference .fam")
            items.sort(key=lambda kv: id_order[kv[0]])

    for split_name, items in rows.items():
        out_path = os.path.join(out_dir, out_template.format(split=split_name))
        with open(out_path, "w") as fh:
            if header:
                fh.write(format_line(header) + "\n")
            for _, line in items:
                fh.write(format_line(line) + "\n")
        print(f"    {split_name}: {len(items)}/{len(split_sets[split_name])} → {out_path}"
              f"{'  (IDs stripped)' if strip_ids else ''}"
              f"{'  (.fam order)' if id_order is not None else '  (INPUT order)'}")


def get_protein_list(args) -> list[str]:
    if args.proteins:
        return args.proteins
    elif args.proteins_file:
        with open(args.proteins_file, "r") as f:
            return [line.strip() for line in f if line.strip()]
    else:
        print("ERROR: Must specify either --proteins or --proteins-file")
        sys.exit(1)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    proteins = get_protein_list(args)

    total_cpus = get_slurm_cpus()
    total_memory_mb = args.memory or get_slurm_memory_mb()

    print("=" * 60)
    print("PLINK Train/Test/Val Split")
    print("=" * 60)
    print(f"  Run name:      {args.run_name}")
    print(f"  Bed prefixes:  {args.bed_prefixes}")
    print(f"  Proteins:      {', '.join(proteins[:5])}{'...' if len(proteins) > 5 else ''} ({len(proteins)} total)")
    print(f"  Cov file:      {args.cov_file or '(none)'}")
    print(f"  Split:         test={args.n_test}, val={args.n_val}, train=remainder")
    print(f"  Seed:          {args.seed}")
    print(f"  Resources:     {total_cpus} CPUs, {total_memory_mb} MB")
    print()

    # 1. Read .fam files
    print("Reading .fam files...")
    all_individuals = {}
    for prefix in args.bed_prefixes:
        all_individuals[prefix] = read_fam(prefix)

    # 2. Verify consistency
    verify_same_individuals(all_individuals)

    ref_prefix = args.bed_prefixes[0]
    individuals = all_individuals[ref_prefix]

    # 3. Compute split
    print("\nComputing split...")
    splits = split_individuals(individuals, args.n_test, args.n_val, args.seed)

    # Pre-compute sets for O(1) lookups in phen/cov splitting
    split_sets = {name: set(ids) for name, ids in splits.items()}

    # Row order of the reference .fam. plink2 --keep preserves it in every split
    # bed, so phen and cov rows are written in this order too (see
    # split_id_keyed_file), whatever the order of the input files.
    id_order = {ind: i for i, ind in enumerate(individuals)}
    if len(id_order) != len(individuals):
        print("ERROR: duplicate (FID, IID) in the reference .fam")
        sys.exit(1)

    # 4. Write keep files
    print("\nWriting keep files...")
    keep_files = write_keep_files(splits, args.bed_out_dir, args.run_name)

    # 5. Write metadata
    print("\nWriting metadata...")
    write_metadata(splits, args.bed_out_dir, args.run_name)

    # 6. Split bed files (parallel across prefixes)
    if not args.skip_bed_split:
        n_prefixes = len(args.bed_prefixes)
        max_parallel = args.parallel_plink or n_prefixes
        # Divide resources among concurrent plink2 jobs
        threads_per_job = args.threads or max(1, total_cpus // max_parallel)
        memory_per_job = max(2000, total_memory_mb // max_parallel)

        print(f"\nSplitting {n_prefixes} bed file(s) "
              f"({max_parallel} parallel, {threads_per_job} threads each, "
              f"{memory_per_job} MB each)")
        run_plink2_splits_parallel(
            args.bed_prefixes, keep_files, args.bed_out_dir,
            args.plink2, threads_per_job, memory_per_job,
            max_parallel, args.dry_run,
        )
    else:
        print("\nSkipping bed split (--skip-bed-split)")

    # 7. Split phen files (parallel across proteins)
    print(f"\n{'=' * 60}")
    print("Splitting .phen files")
    print(f"{'=' * 60}")
    n_phen_workers = min(len(proteins), max(1, total_cpus))
    if len(proteins) > 1 and n_phen_workers > 1:
        print(f"  Processing {len(proteins)} proteins with {n_phen_workers} workers")
        with ThreadPoolExecutor(max_workers=n_phen_workers) as executor:
            futures = {
                executor.submit(
                    split_id_keyed_file,
                    input_path=os.path.join(args.phen_dir, f"{protein}.phen"),
                    split_sets=split_sets,
                    out_dir=args.phen_out_dir,
                    out_template=f"{protein}_{args.run_name}_{{split}}.phen",
                    file_label=f"phen:{protein}",
                    id_order=id_order,
                ): protein
                for protein in proteins
            }
            failed = []
            for future in as_completed(futures):
                protein = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"  ERROR splitting {protein}: {e}")
                    failed.append(protein)
            if failed:
                print(f"ERROR: phen split failed for {len(failed)} protein(s): {', '.join(failed[:10])}")
                sys.exit(1)
    else:
        for protein in proteins:
            print(f"\n  {protein}:")
            split_id_keyed_file(
                input_path=os.path.join(args.phen_dir, f"{protein}.phen"),
                split_sets=split_sets,
                out_dir=args.phen_out_dir,
                out_template=f"{protein}_{args.run_name}_{{split}}.phen",
                file_label=f"phen:{protein}",
                id_order=id_order,
            )

    # 8. Split covariates file
    if args.cov_file:
        print(f"\n{'=' * 60}")
        print("Splitting covariates file")
        print(f"{'=' * 60}")
        cov_out_dir = args.cov_out_dir or args.phen_out_dir
        print(f"\n  Source: {args.cov_file}")
        split_id_keyed_file(
            input_path=args.cov_file,
            split_sets=split_sets,
            out_dir=cov_out_dir,
            out_template=f"{args.run_name}_{{split}}.cov",
            file_label="cov",
            strip_ids=True,
            id_order=id_order,
        )

    # Summary
    print(f"\n{'=' * 60}")
    print("Done!")
    print(f"  Keep files:   {args.bed_out_dir}/keep_files/")
    print(f"  Bed outputs:  {args.bed_out_dir}/")
    print(f"  Phen outputs: {args.phen_out_dir}/")
    if args.cov_file:
        print(f"  Cov outputs:  {args.cov_out_dir or args.phen_out_dir}/")
    print(f"  Metadata:     {args.bed_out_dir}/{args.run_name}_split_meta.sh")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()