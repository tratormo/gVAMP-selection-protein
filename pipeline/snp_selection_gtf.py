#!/usr/bin/env python3
"""
Region-level SNP selection using the regions of build_gene_chunks.py.

Scores each region (the padded window of a protein-coding gene, or an interval
between genes) by max |beta_i| over its SNPs, then greedily selects regions in
descending score order until the target SNP coverage fraction is reached.

Produces a mask file with one integer per line (one line per SNP):
    1 = selected
    2 = not selected

The --target-fraction argument is 1 - threshold of the pipeline config
(e.g. threshold=0.999 -> target_fraction=0.001 = keep 0.1%).
"""

import sys
print(f"Python version: {sys.version}", flush=True)
print("Starting snp_selection_gtf.py...", flush=True)

import argparse
import pickle
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

print("Imports successful", flush=True)


# =============================================================================
# SCORING
# =============================================================================

def score_genes(chunks, beta_abs):
    """
    Score each gene by max |beta| over its SNP window.

    Genes with no SNPs receive score 0 and will never be selected
    (they contribute nothing to coverage either).

    Parameters
    ----------
    chunks   : dict  gene_id -> np.array(int32) of SNP array indices
    beta_abs : np.ndarray  shape (p,), dtype float64

    Returns
    -------
    list of (score, gene_id) sorted descending by score
    """
    scores = []
    for gene_id, snp_idx in chunks.items():
        if len(snp_idx) == 0:
            score = 0.0
        else:
            score = float(np.max(beta_abs[snp_idx]))
        scores.append((score, gene_id))

    scores.sort(key=lambda x: x[0], reverse=True)
    return scores


# =============================================================================
# GREEDY SELECTION
# =============================================================================

def greedy_select(scores, chunks, p, target_fraction):
    """
    Add genes greedily (highest score first) until SNP coverage >= target.

    The union of selected gene windows is tracked as a boolean array for
    O(1) membership testing and O(n_snps_in_gene) union updates.

    Parameters
    ----------
    scores          : list of (score, gene_id) sorted descending
    chunks          : dict gene_id -> np.array(int32)
    p               : int   total number of SNPs
    target_fraction : float stop when |selected| / p >= target_fraction

    Returns
    -------
    selected_mask  : np.ndarray bool, shape (p,)
    selection_log  : list of dicts  (one per selected gene, in selection order)
    """
    target_count = target_fraction * p
    selected_mask = np.zeros(p, dtype=bool)
    selection_log = []

    for score, gene_id in scores:
        snp_idx = chunks[gene_id]

        if len(snp_idx) == 0:
            continue

        # Count novel SNPs (not yet selected)
        novel_mask = ~selected_mask[snp_idx]
        n_novel    = int(novel_mask.sum())

        # Union update
        selected_mask[snp_idx] = True
        n_cumulative = int(selected_mask.sum())

        selection_log.append({
            'gene_id':    gene_id,
            'score':      score,
            'n_snps':     len(snp_idx),
            'n_novel':    n_novel,
            'cumulative': n_cumulative,
        })

        if n_cumulative >= target_count:
            break

    return selected_mask, selection_log


# =============================================================================
# MASK I/O
# =============================================================================

def build_mask(selected_mask):
    """Convert boolean selection mask to 1/2 integer array."""
    mask = np.where(selected_mask, 1, 2).astype(np.int32)
    return mask


def write_mask(path, mask):
    """Write mask as one integer per line."""
    np.savetxt(path, mask, fmt='%d')


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_selection(scores, selection_log, p, output_path):
    """
    Two-panel diagnostic plot.

    Top    : gene score distribution across all genes (log-y)
    Bottom : cumulative SNP coverage as genes are greedily added
    """
    all_scores   = np.array([s for s, _ in scores])
    n_all_genes  = len(all_scores)
    n_sel_genes  = len(selection_log)
    n_sel_snps   = selection_log[-1]['cumulative'] if selection_log else 0
    cumulative   = np.array([r['cumulative'] for r in selection_log])

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # ---- Panel 1: score distribution ----
    ax = axes[0]
    ax.semilogy(np.arange(n_all_genes), all_scores, lw=0.7, color='steelblue')
    ax.axvline(n_sel_genes - 1, color='crimson', lw=1.5, linestyle='--',
               label=f'Cutoff at gene rank {n_sel_genes:,}')
    ax.set_xlabel('Gene rank (by score, descending)', fontsize=10)
    ax.set_ylabel('Score:  max |β|  (log scale)', fontsize=10)
    ax.set_title('Gene score distribution', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ---- Panel 2: cumulative coverage ----
    ax = axes[1]
    ax.plot(np.arange(1, n_sel_genes + 1), cumulative / p * 100,
            lw=1.2, color='darkorange')
    ax.axhline(n_sel_snps / p * 100, color='crimson', lw=1.0, linestyle=':',
               label=f'Final coverage {100*n_sel_snps/p:.3f}%')
    ax.set_xlabel('Genes added (in score order)', fontsize=10)
    ax.set_ylabel('Cumulative SNP coverage (%)', fontsize=10)
    ax.set_title('Greedy SNP coverage curve', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.suptitle(
        f'GTF Gene Selection  |  '
        f'genes selected = {n_sel_genes:,}  |  '
        f'SNPs selected = {n_sel_snps:,} / {p:,}  '
        f'({100*n_sel_snps/p:.3f}%)',
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved plot to {output_path}", flush=True)


def write_selection_log(selection_log, metadata, output_path):
    """
    Write per-gene selection log as TSV.

    Columns: rank, gene_id, gene_name, chrom, start, end,
             score, n_snps, n_novel, cumulative
    """
    fieldnames = [
        'rank', 'gene_id', 'gene_name', 'chrom', 'start', 'end',
        'score', 'n_snps', 'n_novel', 'cumulative',
    ]
    with open(output_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter='\t')
        writer.writeheader()
        for rank, row in enumerate(selection_log, 1):
            gid  = row['gene_id']
            meta = metadata.get(gid, {})
            writer.writerow({
                'rank':       rank,
                'gene_id':    gid,
                'gene_name':  meta.get('gene_name', ''),
                'chrom':      meta.get('chrom', ''),
                'start':      meta.get('start', ''),
                'end':        meta.get('end', ''),
                'score':      f"{row['score']:.6e}",
                'n_snps':     row['n_snps'],
                'n_novel':    row['n_novel'],
                'cumulative': row['cumulative'],
            })
    print(f"Saved selection log to {output_path}", flush=True)


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_pipeline(input_path, output_path, chunks_path, target_fraction):
    """
    Full pipeline: load beta -> score genes -> greedy select -> write mask.

    Parameters
    ----------
    input_path      : str  path to beta binary (float64)
    output_path     : str  path for output mask txt
    chunks_path     : str  path to gene chunks pickle
    target_fraction : float fraction of SNPs to select
    """
    input_path  = Path(input_path)
    output_path = Path(output_path)
    chunks_path = Path(chunks_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- Load beta ----
    print(f"Loading beta vector: {input_path}", flush=True)
    if not input_path.exists():
        raise FileNotFoundError(f"Beta file not found: {input_path}")
    beta = np.fromfile(input_path, dtype=np.float64)
    p    = len(beta)
    print(f"  p = {p:,} SNPs", flush=True)
    beta_abs = np.abs(beta)

    # ---- Load chunks ----
    print(f"Loading gene chunks: {chunks_path}", flush=True)
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    with open(chunks_path, 'rb') as fh:
        payload = pickle.load(fh)

    chunks   = payload['chunks']
    metadata = payload['metadata']
    delta_bp = payload['delta_bp']
    n_snps_expected = payload['n_snps']

    print(f"  {len(chunks):,} gene chunks, delta = {delta_bp:,} bp", flush=True)

    if n_snps_expected != p:
        raise ValueError(
            f"Chunk file was built for p={n_snps_expected:,} SNPs, "
            f"but beta has p={p:,}. Wrong chunks file or BIM mismatch."
        )

    # ---- Score genes ----
    print("Scoring genes by max |β|...", flush=True)
    scores = score_genes(chunks, beta_abs)
    nonzero_scores = sum(1 for s, _ in scores if s > 0)
    print(f"  Genes with score > 0  : {nonzero_scores:,} / {len(scores):,}", flush=True)
    if scores:
        print(f"  Top 5 genes:", flush=True)
        for s, gid in scores[:5]:
            name = metadata.get(gid, {}).get('gene_name', gid)
            print(f"    {name:20s}  {s:.4e}", flush=True)

    # ---- Greedy selection ----
    print(f"Greedy selection, target_fraction = {target_fraction} "
          f"(keep {100*target_fraction:.3f}% of SNPs)...", flush=True)
    selected_mask, selection_log = greedy_select(scores, chunks, p, target_fraction)

    n_genes_sel = len(selection_log)
    n_snps_sel  = int(selected_mask.sum())
    print(f"  Selected {n_genes_sel:,} genes", flush=True)
    print(f"  Selected {n_snps_sel:,} / {p:,} SNPs ({100*n_snps_sel/p:.3f}%)", flush=True)

    # ---- Write mask ----
    mask = build_mask(selected_mask)
    write_mask(output_path, mask)
    print(f"Saved mask to {output_path}", flush=True)

    # ---- Diagnostics ----
    plot_path = output_path.with_suffix('.png')
    plot_selection(scores, selection_log, p, plot_path)

    log_path = output_path.with_suffix('') .with_suffix('.selection.tsv')
    # Avoid clobbering .txt extension: force explicit path
    log_path = Path(str(output_path) + '.selection.tsv')
    write_selection_log(selection_log, metadata, log_path)

    return mask


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'GTF-guided SNP selection from gVAMP beta vector. '
            'Scores genes by max |beta|, greedily selects until target '
            'SNP coverage is reached.'
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        'input',
        help='Path to beta vector (float64 binary)',
    )
    parser.add_argument(
        'output',
        help='Path for output mask file (1/2 per line)',
    )
    parser.add_argument(
        '--chunks', required=True,
        help='Path to gene chunks pickle built by build_gene_chunks.py',
    )
    parser.add_argument(
        '--target-fraction', type=float, default=0.001,
        help=(
            'Fraction of SNPs to select (e.g. 0.001 = 0.1%%). '
            'Equals 1 - threshold of the pipeline config.'
        ),
    )
    return parser.parse_args()


def main():
    print("Parsing arguments...", flush=True)
    args = parse_args()
    print(
        f"Arguments: input={args.input}, output={args.output}, "
        f"chunks={args.chunks}, target_fraction={args.target_fraction}",
        flush=True,
    )

    try:
        run_pipeline(
            input_path      = args.input,
            output_path     = args.output,
            chunks_path     = args.chunks,
            target_fraction = args.target_fraction,
        )
    except Exception as e:
        print(f"ERROR: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()