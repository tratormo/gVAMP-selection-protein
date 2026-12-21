#!/usr/bin/env python3
"""
Build gene chunk mapping from GRCh37 GTF and PLINK BIM file.

For each protein-coding gene, finds all SNP indices (in BIM row order)
that fall within [gene_start - delta, gene_end + delta].

Intergenic chunks fill the gaps between merged gene windows, guaranteeing
100% SNP coverage: every SNP belongs to exactly one chunk (gene or intergenic).

Intergenic splitting:
  Large intergenic gaps are split into subintervals so that no subinterval
  contains more SNPs than max(left_neighbor_snps, right_neighbor_snps), where
  neighbors are the merged gene windows immediately flanking the gap.
  This prevents large intergenic deserts from dominating gene scoring.
  For gaps at chromosome boundaries (no left or right neighbor), the single
  available neighbor size is used as the limit.

Note on overlapping gene windows:
  Padded gene windows can overlap each other (neighbouring genes, large delta).
  Gene chunks still share those SNPs — the overlap is intentional (a SNP near
  two genes contributes to both gene scores).  The intergenic gaps are computed
  from the MERGED union of all padded windows, so no SNP appears in both a gene
  chunk and an intergenic chunk.  The full coverage guarantee is:

      gene chunks (with possible overlap)
    ∪ intergenic chunks (from complement of merged gene windows)
    = all SNPs

Output: pickle file mapping chunk_id -> np.array of SNP indices (int32)
        TSV summary for inspection

Runs ONCE per (run, delta/bw) combination, before the per-protein loop.
The bw parameter (in kb; `bandwidths` of the pipeline config) maps directly to delta:
    delta_bp = bw * 1000

Metadata note:
  Both gene and intergenic chunk metadata store 'start'/'end' as base-pair
  positions.  For intergenic chunks these are the bp of the first/last SNP in
  the (sub)chunk, looked up via the BIM — NOT SNP array indices.  This keeps
  every downstream log/plot on a consistent genomic (bp) axis.
"""

import sys
print(f"Python version: {sys.version}", flush=True)
print("Starting build_gene_chunks.py...", flush=True)

import argparse
import math
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from bisect import bisect_left, bisect_right

print("Imports successful", flush=True)


# =============================================================================
# GTF PARSING
# =============================================================================

def _extract_attr(attrs_str, key):
    """Extract quoted attribute value from a GTF attribute string."""
    tag = f'{key} "'
    idx = attrs_str.find(tag)
    if idx == -1:
        return ''
    start = idx + len(tag)
    end = attrs_str.find('"', start)
    return attrs_str[start:end]


def parse_gtf_protein_coding_genes(gtf_path):
    """
    Parse GTF file and return one row per protein-coding gene.

    Reads only 'gene' feature lines where gene_biotype == protein_coding.
    Chromosome names are normalised (chr prefix stripped) to match BIM format.

    Parameters
    ----------
    gtf_path : str or Path

    Returns
    -------
    pd.DataFrame with columns: chrom, start, end, gene_id, gene_name
        start/end are 1-based, inclusive (GTF convention, matches BIM bp)
    """
    print(f"Parsing GTF: {gtf_path}", flush=True)

    records      = []
    seen_gene_ids = set()   # for deduplication after version-suffix stripping
    n_data_lines = 0
    n_gene_lines = 0

    # Diagnostic accumulators — populated only until we have seen enough
    sample_feature_types = set()
    sample_gene_attrs    = []   # first 3 'gene' attribute strings for inspection
    sample_biotypes      = set()

    with open(gtf_path, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            n_data_lines += 1

            fields = line.rstrip('\n').split('\t')
            if len(fields) < 9:
                continue

            feature = fields[2]

            # Collect feature types seen in first 10k lines for diagnostics
            if n_data_lines <= 10000:
                sample_feature_types.add(feature)

            if feature != 'gene':
                continue

            n_gene_lines += 1
            attrs = fields[8]

            # Collect sample attribute strings
            if len(sample_gene_attrs) < 3:
                sample_gene_attrs.append(attrs[:200])

            # Extract biotype — try both common GTF attribute key names
            biotype = _extract_attr(attrs, 'gene_biotype')
            if not biotype:
                biotype = _extract_attr(attrs, 'gene_type')   # GENCODE style

            # Collect sample biotypes for diagnostics
            if len(sample_biotypes) < 20:
                sample_biotypes.add(biotype)

            if biotype != 'protein_coding':
                continue

            chrom = fields[0].replace('chr', '')

            try:
                start = int(fields[3])
                end   = int(fields[4])
            except ValueError:
                continue

            gene_id   = _extract_attr(attrs, 'gene_id')
            gene_name = _extract_attr(attrs, 'gene_name')

            # Strip version and remap suffixes:
            #   ENSG00000308415.1_2  ->  ENSG00000308415
            #   ENSG00000308415.1    ->  ENSG00000308415
            # Ensures the same gene remapped to multiple loci is deduplicated
            # (first occurrence, i.e. primary mapping, wins).
            gene_id_base = gene_id.split('.')[0]
            if gene_id_base in seen_gene_ids:
                continue
            seen_gene_ids.add(gene_id_base)

            records.append({
                'chrom':     chrom,
                'start':     start,
                'end':       end,
                'gene_id':   gene_id_base,
                'gene_name': gene_name,
            })

    print(f"  Scanned {n_data_lines:,} data lines", flush=True)
    print(f"  Feature types seen (first 10k lines): {sorted(sample_feature_types)}",
          flush=True)
    print(f"  'gene' feature lines total: {n_gene_lines:,}", flush=True)
    print(f"  Sample biotypes seen: {sorted(sample_biotypes)}", flush=True)

    if sample_gene_attrs:
        print(f"  Sample 'gene' attribute string:", flush=True)
        for s in sample_gene_attrs:
            print(f"    {s}", flush=True)

    if not records:
        raise ValueError(
            "No protein-coding genes found in GTF. "
            "Check that:\n"
            "  1. The GTF has 'gene' feature rows (field 3)\n"
            "  2. Those rows have gene_biotype \"protein_coding\" "
            "or gene_type \"protein_coding\" in field 9\n"
            "  3. The file is not gzip-compressed "
            "(decompress with: gunzip file.gtf.gz)\n"
            f"  Sample attribute strings printed above."
        )

    df = pd.DataFrame(records)

    print(f"  Found {len(df):,} protein-coding genes", flush=True)
    print(f"  Chromosomes in GTF: {sorted(df['chrom'].unique())}", flush=True)

    return df


# =============================================================================
# BIM PARSING
# =============================================================================

def parse_bim(bim_path):
    """
    Parse PLINK BIM file.

    Returns
    -------
    pd.DataFrame with columns: chrom, snp_id, cm, bp, a1, a2
        Integer row index = SNP array index in beta vector.
    """
    print(f"Parsing BIM: {bim_path}", flush=True)

    df = pd.read_csv(
        bim_path,
        sep=r'\s+',
        header=None,
        names=['chrom', 'snp_id', 'cm', 'bp', 'a1', 'a2'],
        dtype={'chrom': str, 'bp': np.int64},
    )

    df['chrom'] = df['chrom'].str.replace('chr', '', regex=False)

    print(f"  Loaded {len(df):,} SNPs", flush=True)
    print(f"  Chromosomes in BIM: {sorted(df['chrom'].unique())}", flush=True)

    return df


# =============================================================================
# INTERVAL UTILITIES
# =============================================================================

def merge_intervals(intervals):
    """
    Merge a list of (start, end) intervals into a sorted list of
    non-overlapping intervals.

    Parameters
    ----------
    intervals : list of (int, int)

    Returns
    -------
    list of (int, int)  sorted by start, non-overlapping
    """
    if not intervals:
        return []

    sorted_ivs = sorted(intervals, key=lambda x: x[0])
    merged = [list(sorted_ivs[0])]

    for lo, hi in sorted_ivs[1:]:
        if lo <= merged[-1][1] + 1:          # adjacent or overlapping
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    return [(a, b) for a, b in merged]


def complement_intervals(merged, bp_min, bp_max):
    """
    Return the complement of a sorted, non-overlapping interval list
    within [bp_min, bp_max].  These are the intergenic gaps.

    Parameters
    ----------
    merged : list of (int, int)   sorted, non-overlapping
    bp_min : int
    bp_max : int

    Returns
    -------
    list of (int, int)
    """
    gaps = []
    cursor = bp_min

    for lo, hi in merged:
        if cursor < lo:
            gaps.append((cursor, lo - 1))
        cursor = max(cursor, hi + 1)

    if cursor <= bp_max:
        gaps.append((cursor, bp_max))

    return gaps


# =============================================================================
# INTERGENIC SPLITTING
# =============================================================================

def split_snp_indices(snp_indices, max_size):
    """
    Split an array of SNP indices into subchunks of at most max_size SNPs.

    Subchunks are as equal in size as possible (np.array_split semantics).

    Parameters
    ----------
    snp_indices : np.ndarray  int32
    max_size    : int  maximum SNPs per subchunk (must be >= 1)

    Returns
    -------
    list of np.ndarray
    """
    n = len(snp_indices)
    if n == 0 or max_size <= 0:
        return [snp_indices]
    n_chunks = math.ceil(n / max_size)
    return [arr for arr in np.array_split(snp_indices, n_chunks)]


def snp_count_in_interval(chrom, lo, hi, chrom_snps):
    """Count SNPs in [lo, hi] on chrom without allocating the index array."""
    if chrom not in chrom_snps:
        return 0
    bp_arr = chrom_snps[chrom]['bp']
    return bisect_right(bp_arr, hi) - bisect_left(bp_arr, lo)


# =============================================================================
# CHUNK BUILDING
# =============================================================================

def build_chunks(genes_df, bim_df, delta_bp):
    """
    Build gene chunks and intergenic chunks, together covering all SNPs.

    Gene chunks
    -----------
    Each protein-coding gene g gets a padded window [start-delta, end+delta].
    Neighbouring gene windows may overlap — SNPs in the overlap appear in
    both gene chunks.  This is intentional.

    Intergenic chunks
    -----------------
    The complement of the MERGED union of all padded gene windows on each
    chromosome.  Large intergenic gaps are split into subintervals so that
    no subinterval exceeds max(left_neighbor_snps, right_neighbor_snps) SNPs,
    where neighbors are the merged gene windows immediately flanking the gap.
    This prevents large intergenic deserts from unfairly dominating scoring.

    100% coverage guarantee
    -----------------------
    Every SNP on a chromosome that appears in the BIM is either:
      - inside at least one gene window  (covered by one or more gene chunks), or
      - inside an intergenic gap         (covered by exactly one intergenic chunk).
    SNPs on chromosomes absent from the GTF (e.g. MT) are assigned to a
    single whole-chromosome intergenic chunk (no splitting applied).

    Parameters
    ----------
    genes_df  : pd.DataFrame
    bim_df    : pd.DataFrame
    delta_bp  : int

    Returns
    -------
    chunks   : dict  chunk_id -> np.array(int32)  of SNP array indices
    metadata : dict  chunk_id -> {chrom, start, end, gene_name,
                                   chunk_type, n_snps}
        chunk_type is 'gene' or 'intergenic'
        start/end are base-pair positions for BOTH chunk types.
    """
    print(f"Building chunks with delta = {delta_bp:,} bp ...", flush=True)

    # Global SNP index -> bp.  Used to record intergenic chunk start/end as
    # base pairs (the chunk index arrays remain the source of truth for
    # selection; this lookup only feeds human-readable metadata).
    bp_by_idx = bim_df['bp'].values

    # ------------------------------------------------------------------
    # Per-chromosome sorted SNP lookup
    # ------------------------------------------------------------------
    chrom_snps = {}
    for chrom, grp in bim_df.groupby('chrom'):
        sg = grp.sort_values('bp')
        chrom_snps[chrom] = {
            'bp':  sg['bp'].values,
            'idx': sg.index.values.astype(np.int32),
        }

    chunks   = {}
    metadata = {}

    def snps_in_range(chrom, lo, hi):
        """Return SNP indices in [lo, hi] on chrom."""
        if chrom not in chrom_snps:
            return np.array([], dtype=np.int32)
        bp_arr  = chrom_snps[chrom]['bp']
        idx_arr = chrom_snps[chrom]['idx']
        left  = bisect_left(bp_arr,  lo)
        right = bisect_right(bp_arr, hi)
        return idx_arr[left:right].copy()

    # ------------------------------------------------------------------
    # Pass 1: gene chunks
    # Collect padded intervals per chromosome for gap computation.
    # ------------------------------------------------------------------
    n_gene_empty = 0
    padded_by_chrom = {}

    for _, gene in genes_df.iterrows():
        chrom   = gene['chrom']
        gene_id = gene['gene_id']
        lo      = int(gene['start']) - delta_bp
        hi      = int(gene['end'])   + delta_bp

        snp_indices = snps_in_range(chrom, lo, hi)
        if len(snp_indices) == 0:
            n_gene_empty += 1

        chunks[gene_id]   = snp_indices
        metadata[gene_id] = {
            'chrom':      chrom,
            'start':      int(gene['start']),
            'end':        int(gene['end']),
            'gene_name':  gene['gene_name'],
            'chunk_type': 'gene',
            'n_snps':     len(snp_indices),
        }

        padded_by_chrom.setdefault(chrom, []).append((lo, hi))

    n_genes = len(genes_df)
    print(f"  Gene chunks built    : {n_genes:,}  "
          f"(empty: {n_gene_empty:,})", flush=True)

    # ------------------------------------------------------------------
    # Pass 2: intergenic chunks with size-bounded splitting
    #
    # For each gap between merged gene windows on a chromosome:
    #   max_size = max(snps_in_left_merged_window, snps_in_right_merged_window)
    #   split the gap's SNPs into ceil(n/max_size) equal subchunks
    #
    # For gaps at chromosome flanks (no left or right neighbor):
    #   use the single available neighbor's SNP count as max_size.
    #
    # If a chromosome has no gene windows at all, one unsplit intergenic
    # chunk covers the whole chromosome.
    # ------------------------------------------------------------------
    n_intergenic       = 0
    n_intergenic_empty = 0
    n_splits_total     = 0

    for chrom, c_data in chrom_snps.items():
        bp_arr = c_data['bp']
        bp_min = int(bp_arr[0])
        bp_max = int(bp_arr[-1])

        # Chromosome absent from GTF entirely -> one whole-chrom intergenic chunk
        if chrom not in padded_by_chrom:
            chunk_id    = f"intergenic_{chrom}_0"
            snp_indices = c_data['idx'].copy()
            chunks[chunk_id]   = snp_indices
            metadata[chunk_id] = {
                'chrom':      chrom,
                'start':      bp_min,
                'end':        bp_max,
                'gene_name':  '',
                'chunk_type': 'intergenic',
                'n_snps':     len(snp_indices),
            }
            n_intergenic += 1
            if len(snp_indices) == 0:
                n_intergenic_empty += 1
            continue

        # Merge padded gene windows on this chromosome
        merged = merge_intervals(padded_by_chrom[chrom])

        # Pre-compute SNP count for each merged interval (used for sizing)
        merged_snp_counts = [
            snp_count_in_interval(chrom, lo, hi, chrom_snps)
            for lo, hi in merged
        ]

        # Gaps between merged windows (and chromosome flanks)
        gaps = complement_intervals(merged, bp_min, bp_max)

        # For each gap, determine its left and right neighboring merged windows.
        # gaps[j] lies between merged[j-1] (left) and merged[j] (right),
        # using the complement_intervals ordering where gaps are in the same
        # positional order as merged intervals.
        # Re-derive neighbor indices by matching gap positions to merged list.
        # A gap at (gap_lo, gap_hi) has:
        #   left neighbor  = last merged[i] with merged[i][1] < gap_lo
        #   right neighbor = first merged[i] with merged[i][0] > gap_hi
        merged_starts = [m[0] for m in merged]
        merged_ends   = [m[1] for m in merged]

        for j, (gap_lo, gap_hi) in enumerate(gaps):
            snp_indices = snps_in_range(chrom, gap_lo, gap_hi)

            # Find left neighbor: last merged interval ending before gap_lo
            left_idx  = bisect_right(merged_ends, gap_lo - 1) - 1
            # Find right neighbor: first merged interval starting after gap_hi
            right_idx = bisect_left(merged_starts, gap_hi + 1)

            left_n  = merged_snp_counts[left_idx]  if left_idx  >= 0                    else 0
            right_n = merged_snp_counts[right_idx] if right_idx < len(merged_snp_counts) else 0

            # max_size: use max of available neighbors; fall back to len(snp_indices)
            # so an isolated chunk (no neighbors) is never split.
            if left_n == 0 and right_n == 0:
                max_size = max(len(snp_indices), 1)
            elif left_n == 0:
                max_size = max(right_n, 1)
            elif right_n == 0:
                max_size = max(left_n, 1)
            else:
                max_size = max(left_n, right_n)

            subchunks = split_snp_indices(snp_indices, max_size)
            n_sub     = len(subchunks)
            if n_sub > 1:
                n_splits_total += n_sub - 1

            for k, sub_idx in enumerate(subchunks):
                chunk_id = f"intergenic_{chrom}_{j}" if n_sub == 1 \
                           else f"intergenic_{chrom}_{j}_{k}"

                # start/end as base pairs (bp of first / last SNP in subchunk).
                # Falls back to the gap bp bounds for an empty subchunk.
                if len(sub_idx) > 0:
                    start_bp = int(bp_by_idx[sub_idx[0]])
                    end_bp   = int(bp_by_idx[sub_idx[-1]])
                else:
                    start_bp = gap_lo
                    end_bp   = gap_hi

                chunks[chunk_id]   = sub_idx
                metadata[chunk_id] = {
                    'chrom':      chrom,
                    'start':      start_bp,
                    'end':        end_bp,
                    'gene_name':  '',
                    'chunk_type': 'intergenic',
                    'n_snps':     len(sub_idx),
                }
                n_intergenic += 1
                if len(sub_idx) == 0:
                    n_intergenic_empty += 1

    print(f"  Intergenic chunks    : {n_intergenic:,}  "
          f"(empty: {n_intergenic_empty:,},  "
          f"extra splits: {n_splits_total:,})", flush=True)
    print(f"  Total chunks         : {len(chunks):,}", flush=True)

    # ------------------------------------------------------------------
    # Coverage verification
    # ------------------------------------------------------------------
    _verify_coverage(chunks, metadata, bim_df)

    return chunks, metadata


def _verify_coverage(chunks, metadata, bim_df):
    """
    Verify that gene chunks + intergenic chunks cover every SNP.
    Prints a coverage summary and warns if any SNPs are missed.
    """
    p = len(bim_df)

    gene_snps = [v for k, v in chunks.items()
                 if metadata[k]['chunk_type'] == 'gene' and len(v) > 0]
    gene_covered = (np.unique(np.concatenate(gene_snps))
                    if gene_snps else np.array([], dtype=np.int32))

    ig_snps = [v for k, v in chunks.items()
               if metadata[k]['chunk_type'] == 'intergenic' and len(v) > 0]
    ig_covered = (np.unique(np.concatenate(ig_snps))
                  if ig_snps else np.array([], dtype=np.int32))

    all_covered = np.unique(np.concatenate([gene_covered, ig_covered])) \
        if len(gene_covered) + len(ig_covered) > 0 \
        else np.array([], dtype=np.int32)

    pct_gene = 100.0 * len(gene_covered) / p if p > 0 else 0.0
    pct_ig   = 100.0 * len(ig_covered)   / p if p > 0 else 0.0
    pct_all  = 100.0 * len(all_covered)  / p if p > 0 else 0.0

    print(f"  Coverage — gene windows : {len(gene_covered):,} / {p:,} "
          f"({pct_gene:.1f}%)", flush=True)
    print(f"  Coverage — intergenic   : {len(ig_covered):,} / {p:,} "
          f"({pct_ig:.1f}%)", flush=True)
    print(f"  Coverage — total        : {len(all_covered):,} / {p:,} "
          f"({pct_all:.1f}%)", flush=True)

    if len(all_covered) < p:
        missing = p - len(all_covered)
        print(f"  WARNING: {missing:,} SNPs not covered "
              f"(chromosomes absent from GTF, e.g. MT/unplaced).", flush=True)
    else:
        print(f"  Coverage check PASSED: all {p:,} SNPs covered.", flush=True)


# =============================================================================
# I/O
# =============================================================================

def save_chunks(chunks, metadata, output_path, delta_bp, n_snps):
    """Save chunks as pickle with provenance metadata."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        'chunks':   chunks,
        'metadata': metadata,
        'delta_bp': delta_bp,
        'n_snps':   n_snps,
    }

    with open(output_path, 'wb') as fh:
        pickle.dump(payload, fh, protocol=4)

    print(f"Saved chunk pickle to {output_path}", flush=True)
    print(f"  File size: {output_path.stat().st_size / 1e6:.1f} MB", flush=True)

    # Human-readable TSV summary
    summary_path = output_path.with_suffix('.tsv')
    rows = [
        {
            'chunk_id':   cid,
            'chunk_type': meta['chunk_type'],
            'gene_name':  meta['gene_name'],
            'chrom':      meta['chrom'],
            'start':      meta['start'],
            'end':        meta['end'],
            'span_bp':    meta['end'] - meta['start'],
            'n_snps':     meta['n_snps'],
        }
        for cid, meta in metadata.items()
    ]
    summary_df = pd.DataFrame(rows)
    summary_df['_chrom_sort'] = pd.to_numeric(summary_df['chrom'], errors='coerce')
    summary_df = (summary_df
                  .sort_values(['_chrom_sort', 'start'])
                  .drop(columns='_chrom_sort'))
    summary_df.to_csv(summary_path, sep='\t', index=False)
    print(f"Saved summary TSV to {summary_path}", flush=True)

    gene_df = summary_df[summary_df['chunk_type'] == 'gene']
    ig_df   = summary_df[summary_df['chunk_type'] == 'intergenic']
    print(f"  Gene chunks      : {len(gene_df):,}  "
          f"(median SNPs/chunk: {gene_df['n_snps'].median():.0f}, "
          f"max: {gene_df['n_snps'].max():,})", flush=True)
    print(f"  Intergenic chunks: {len(ig_df):,}  "
          f"(median SNPs/chunk: {ig_df['n_snps'].median():.0f}, "
          f"max: {ig_df['n_snps'].max():,})", flush=True)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'Build gene + intergenic chunk mapping from GTF + BIM. '
            'Gene chunks use padded windows [start-delta, end+delta]. '
            'Intergenic chunks fill the complement and are split so that '
            'no subinterval exceeds max(left_neighbor_snps, right_neighbor_snps), '
            'guaranteeing 100%% SNP coverage.'
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--gtf',      required=True,
                        help='Path to GRCh37 GTF file')
    parser.add_argument('--bim',      required=True,
                        help='Path to PLINK BIM file')
    parser.add_argument('--delta-kb', type=int, default=1,
                        help='Buffer around each gene in kb (= bw parameter in pipeline)')
    parser.add_argument('--output',   required=True,
                        help='Output pickle path (.pkl)')
    return parser.parse_args()


def main():
    args = parse_args()
    delta_bp = args.delta_kb * 1000

    print(f"delta_kb = {args.delta_kb}  =>  delta_bp = {delta_bp:,}", flush=True)

    genes_df = parse_gtf_protein_coding_genes(args.gtf)
    bim_df   = parse_bim(args.bim)

    chunks, metadata = build_chunks(genes_df, bim_df, delta_bp)

    save_chunks(
        chunks      = chunks,
        metadata    = metadata,
        output_path = args.output,
        delta_bp    = delta_bp,
        n_snps      = len(bim_df),
    )

    print("Done.", flush=True)


if __name__ == '__main__':
    main()
