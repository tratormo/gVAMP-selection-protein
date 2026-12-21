#!/usr/bin/env python3
"""
maf_groups.py  —  Create quantile-based MAF group files for one-hot encoded PLINK BED datasets.

MAF is computed from the original (non-encoded) BED restricted to training individuals,
then each SNP's group label is replicated channels_per_snp times to match the encoded BED.

Usage:
    python maf_groups.py \
        --beds            /path/to/880k_channels /path/to/8mil_channels \
        --original-beds   /path/to/880k_original /path/to/8mil_original \
        --ids-train       /path/to/run_train.ids \
        --k               10 \
        --channels-per-snp 3 \
        --out-dir         /path/to/output \
        [--plink          plink]
"""

import argparse
import subprocess
import tempfile
import sys
from pathlib import Path

# Paths come from the paths file (config/paths.env, or the file named by $GVAMP_PATHS).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "config"))
from load_paths import PATHS  # noqa: E402

import numpy as np
import pandas as pd


def compute_maf(original_prefix: Path, ids_train: Path, plink_bin: str, tmpdir: Path) -> pd.DataFrame:
    """
    Run plink/plink2 --freq --keep on the original (non-encoded) BED restricted to
    training individuals. Returns a dataframe with a 'MAF' column in BIM order.

    plink1 outputs .frq  with column MAF (already minor allele frequency).
    plink2 outputs .afreq with column ALT_FREQS (alt allele frequency, not necessarily minor).
    We detect which format was produced and normalise to MAF = min(freq, 1-freq).
    """
    out_prefix = tmpdir / original_prefix.name
    cmd = [
        plink_bin,
        "--bfile",  str(original_prefix),
        "--keep",   str(ids_train),
        "--freq",
        "--out",    str(out_prefix),
        "--silent",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] plink --freq failed for {original_prefix}:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)

    # plink1 → .frq,  plink2 → .afreq
    frq_file = out_prefix.with_suffix(".frq")
    afrq_file = out_prefix.with_suffix(".afreq")

    if frq_file.exists():
        df = pd.read_csv(frq_file, sep=r"\s+")
        maf = df["MAF"].astype(float)
    elif afrq_file.exists():
        df = pd.read_csv(afrq_file, sep=r"\s+")
        # plink2 column is ALT_FREQS = alt allele frequency; convert to MAF
        alt_freq = df["ALT_FREQS"].astype(float)
        maf = alt_freq.clip(upper=0.5)          # replaced on the next line by min(f, 1 - f)
        maf = maf.where(alt_freq <= 0.5, 1.0 - alt_freq)
        df = df.copy()
        df["MAF"] = maf
    else:
        print(
            f"[ERROR] Expected .frq or .afreq file not found under {tmpdir}.\n"
            f"        plink stdout: {result.stdout}\n"
            f"        plink stderr: {result.stderr}",
            file=sys.stderr,
        )
        sys.exit(1)

    return df


def assign_quantile_groups(maf: pd.Series, k: int) -> np.ndarray:
    """
    Assign each SNP to one of k groups (0-indexed: 0 .. k-1) by MAF quantile.

    - np.unique() on bin edges collapses duplicates (e.g. MAF=0 spike).
    - np.clip guarantees the result is strictly in [0, k-1].
    """
    quantiles  = np.linspace(0, 100, k + 1)
    bin_edges  = np.percentile(maf.values, quantiles)
    bin_edges  = np.unique(bin_edges)

    groups = np.digitize(maf.values, bin_edges[1:], right=False)
    groups = np.clip(groups, 0, k - 1)

    assert groups.min() == 0,       "Group indices must start at 0"
    assert groups.max() <= k - 1,   f"Group indices exceed maximum {k - 1}"

    return groups


def count_bim_lines(bim_path: Path) -> int:
    with open(bim_path) as f:
        return sum(1 for _ in f)


def print_summary(name: str, groups: np.ndarray, maf: pd.Series, k: int, channels_per_snp: int):
    print(f"\n{'─'*65}")
    print(f"  {name}")
    print(f"  {len(maf):,} SNPs × {channels_per_snp} channels = {len(maf)*channels_per_snp:,} rows | K={k} groups (0–{k-1})")
    print(f"{'─'*65}")
    for g in range(k):
        mask = groups == g
        n    = mask.sum()
        if n == 0:
            print(f"  group {g:2d}  (empty)")
            continue
        lo, hi = maf.values[mask].min(), maf.values[mask].max()
        print(f"  group {g:2d}  MAF [{lo:.4f} – {hi:.4f}]  SNPs={n:>9,}  rows={n*channels_per_snp:>9,}")
    print(f"{'─'*65}")


def process_pair(
    channels_prefix:  Path,
    original_prefix:  Path,
    ids_train:        Path,
    channels_per_snp: int,
    k:                int,
    out_dir:          Path,
    plink_bin:        str,
    tmpdir:           Path,
):
    print(f"\n[INFO] Processing {channels_prefix.name} ...", flush=True)
    print(f"       MAF source: {original_prefix}")
    print(f"       Train IDs:  {ids_train}")

    # ── 1. Compute MAF on training individuals from original (non-encoded) BED ──
    df  = compute_maf(original_prefix, ids_train, plink_bin, tmpdir)
    maf = df["MAF"].astype(float)
    n_snps_original = len(maf)

    # ── 2. Sanity check: channels BIM must be exactly n_snps × channels_per_snp ──
    channels_bim = channels_prefix.with_suffix(".bim")
    if not channels_bim.exists():
        print(f"[ERROR] Channels BIM not found: {channels_bim}", file=sys.stderr)
        sys.exit(1)

    n_rows_channels = count_bim_lines(channels_bim)
    expected        = n_snps_original * channels_per_snp

    if n_rows_channels != expected:
        print(
            f"[ERROR] BIM row count mismatch for {channels_prefix.name}:\n"
            f"        {n_snps_original} original SNPs × {channels_per_snp} channels "
            f"= {expected} expected, but channels BIM has {n_rows_channels} rows.",
            file=sys.stderr,
        )
        sys.exit(1)

    # ── 3. Assign quantile groups (one per original SNP) ──
    groups = assign_quantile_groups(maf, k)

    # ── 4. Replicate: each SNP's group label repeated channels_per_snp times ──
    groups_channels = np.repeat(groups, channels_per_snp)
    assert len(groups_channels) == n_rows_channels

    # ── 5. Write .grp (one integer per line, channels-BIM order, 0-indexed) ──
    grp_path = out_dir / (channels_prefix.name + ".grp")
    np.savetxt(grp_path, groups_channels, fmt="%d")
    print(f"[INFO] Written: {grp_path}  ({n_rows_channels:,} lines)")

    print_summary(channels_prefix.name, groups, maf, k, channels_per_snp)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create MAF-quantile group files for one-hot encoded PLINK BED datasets. "
            "MAF is computed from the original (non-encoded) BED restricted to training "
            "individuals, then each group label is replicated channels_per_snp times."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--beds", nargs="+", required=True,
        help="One-hot encoded (channels) BED prefixes — one .grp file is produced per entry.",
    )
    parser.add_argument(
        "--original-beds", nargs="+", required=True,
        help=(
            "Original (non-encoded) BED prefixes paired with --beds (same order). "
            "MAF is computed from these. "
            f"reduced panel: {PATHS['BED_REDUCED']}  "
            f"dense panel: {PATHS['BED_DENSE']}"
        ),
    )
    parser.add_argument(
        "--ids-train", type=Path, required=True,
        help="Two-column (FID IID) file of training individuals used for MAF computation.",
    )
    parser.add_argument(
        "--channels-per-snp", type=int, default=3,
        help=(
            "Number of one-hot channels per SNP in the encoded BED. "
            "Currently always 3 (one per genotype class 0/1/2); "
            "change here if encoding scheme changes."
        ),
    )
    parser.add_argument(
        "--k", type=int, default=10,
        help="Number of MAF quantile groups. Groups are 0-indexed: 0 .. k-1.",
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True,
        help="Directory to write .grp files.",
    )
    parser.add_argument(
        "--plink", default="plink",
        help="Path to plink binary.",
    )
    args = parser.parse_args()

    # ── Validate paired lists ──
    if len(args.beds) != len(args.original_beds):
        print(
            f"[ERROR] --beds ({len(args.beds)}) and --original-beds ({len(args.original_beds)}) "
            f"must have the same number of entries.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.k < 1:
        print("[ERROR] --k must be >= 1", file=sys.stderr)
        sys.exit(1)

    if args.channels_per_snp < 1:
        print("[ERROR] --channels-per-snp must be >= 1", file=sys.stderr)
        sys.exit(1)

    if not args.ids_train.exists():
        print(f"[ERROR] --ids-train file not found: {args.ids_train}", file=sys.stderr)
        sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="maf_groups_") as tmpdir:
        for channels_str, original_str in zip(args.beds, args.original_beds):

            channels_prefix = Path(channels_str)
            original_prefix = Path(original_str)

            # Strip recognised extensions so both foo and foo.bed work
            for pfx in (channels_prefix, original_prefix):
                if pfx.suffix in (".bed", ".bim", ".fam"):
                    pfx = pfx.with_suffix("")

            channels_prefix = channels_prefix.with_suffix("") if channels_prefix.suffix in (".bed",".bim",".fam") else channels_prefix
            original_prefix = original_prefix.with_suffix("") if original_prefix.suffix in (".bed",".bim",".fam") else original_prefix

            if not original_prefix.with_suffix(".bed").exists():
                print(f"[WARN] Original BED not found, skipping: {original_prefix}.bed", file=sys.stderr)
                continue

            if not channels_prefix.with_suffix(".bim").exists():
                print(f"[WARN] Channels BIM not found, skipping: {channels_prefix}.bim", file=sys.stderr)
                continue

            process_pair(
                channels_prefix  = channels_prefix,
                original_prefix  = original_prefix,
                ids_train        = args.ids_train,
                channels_per_snp = args.channels_per_snp,
                k                = args.k,
                out_dir          = args.out_dir,
                plink_bin        = args.plink,
                tmpdir           = Path(tmpdir),
            )

    print("\n[DONE]")


if __name__ == "__main__":
    main()