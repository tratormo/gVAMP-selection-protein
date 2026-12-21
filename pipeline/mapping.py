#!/usr/bin/env python3
"""
Map a group file from sparse (880k) to dense (8mil) SNP representation.

Takes a group file for ~880k SNPs and maps it to ~8mil SNPs by:
1. Finding contiguous intervals of selected SNPs (value 1)
2. Extending each interval by 1% on each side
3. Marking all dense SNPs within those (chromosome, position) ranges as selected
4. (OPTIONAL) Rounding the selection up to whole SVD blocks:
     - Every SNP in a block containing at least one selected SNP becomes selected
     - This enforces block-alignment required by the block-SVD preprocessing
     - Emits a selected_blocks.txt listing block IDs (in the full SVD's
       numbering, to be renumbered later by the filter step)

The sparse .bim has one line per SNP. The dense .bim may be in genotype-class coding
(three consecutive lines per SNP with the same position): all lines of a SNP inside a
range are then selected together.
Intervals are chromosome-aware to avoid matching positions across chromosomes.
Step 4 is used only when the pipeline runs with a precomputed block file for the dense
panel (online_svd=0); the manuscript runs compute the blocks on the selected SNPs instead.
"""

import argparse
import struct
import sys
import numpy as np
from pathlib import Path
from math import ceil


# =============================================================================
# BIM / GRP I/O
# =============================================================================

def read_bim_chr_positions(bim_path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Read chromosome and position from a .bim file.

    Returns:
        chr_numeric: array of chromosome numbers (1-22, X=23, Y=24, MT=25)
        positions: array of base-pair positions (column 4 of .bim)
    """
    with open(bim_path, 'r') as f:
        n_lines = sum(1 for _ in f)

    chromosomes = np.empty(n_lines, dtype='U2')
    positions = np.empty(n_lines, dtype=np.int64)

    with open(bim_path, 'r') as f:
        for i, line in enumerate(f):
            parts = line.split(None, 4)
            chromosomes[i] = parts[0]
            positions[i] = int(parts[3])

    chr_numeric = np.zeros(n_lines, dtype=np.int8)
    for i in range(1, 23):
        chr_numeric[chromosomes == str(i)] = i
    chr_numeric[chromosomes == 'X'] = 23
    chr_numeric[chromosomes == 'Y'] = 24
    chr_numeric[(chromosomes == 'MT') | (chromosomes == 'M')] = 25

    return chr_numeric, positions


def read_grp_file(grp_path: str) -> np.ndarray:
    return np.loadtxt(grp_path, dtype=np.int8)


def write_grp_file(grp: np.ndarray, output_path: str):
    np.savetxt(output_path, grp, fmt='%d')


# =============================================================================
# Interval logic of the sparse-to-dense mapping
# =============================================================================

def find_intervals(grp: np.ndarray, chromosomes: np.ndarray) -> list[tuple[int, int]]:
    is_one = grp == 1
    if not np.any(is_one):
        return []

    chr_change = np.concatenate([[True], chromosomes[1:] != chromosomes[:-1]])

    prev_is_one = np.concatenate([[False], is_one[:-1]])
    interval_starts = is_one & (~prev_is_one | chr_change)

    next_is_one = np.concatenate([is_one[1:], [False]])
    next_chr_change = np.concatenate([chromosomes[1:] != chromosomes[:-1], [True]])
    interval_ends = is_one & (~next_is_one | next_chr_change)

    start_indices = np.where(interval_starts)[0]
    end_indices = np.where(interval_ends)[0]

    return list(zip(start_indices.tolist(), end_indices.tolist()))


def extend_intervals_to_position_ranges(
    intervals: list[tuple[int, int]],
    chromosomes: np.ndarray,
    positions: np.ndarray
) -> list[tuple[int, int, int]]:
    if not intervals:
        return []

    max_idx = len(positions) - 1
    position_ranges = []

    for start_idx, end_idx in intervals:
        n_ones = end_idx - start_idx + 1
        extension = ceil(0.01 * n_ones)
        chrom = chromosomes[start_idx]

        ext_start_idx = max(0, start_idx - extension)
        while ext_start_idx < start_idx and chromosomes[ext_start_idx] != chrom:
            ext_start_idx += 1

        ext_end_idx = min(max_idx, end_idx + extension)
        while ext_end_idx > end_idx and chromosomes[ext_end_idx] != chrom:
            ext_end_idx -= 1

        position_ranges.append((chrom, positions[ext_start_idx], positions[ext_end_idx]))

    return position_ranges


def merge_intervals(intervals):
    if not intervals:
        return []
    sorted_ivls = sorted(intervals)
    merged = [sorted_ivls[0]]
    for start, end in sorted_ivls[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def create_dense_grp(
    dense_chr: np.ndarray,
    dense_pos: np.ndarray,
    intervals: list[tuple[int, int, int]]
) -> np.ndarray:
    n = len(dense_pos)
    grp = np.full(n, 2, dtype=np.int8)
    if not intervals:
        return grp

    chr_intervals = {}
    for chrom, start_pos, end_pos in intervals:
        chr_intervals.setdefault(chrom, []).append((start_pos, end_pos))

    for chrom, ivls in chr_intervals.items():
        chr_mask = dense_chr == chrom
        chr_indices = np.where(chr_mask)[0]
        if len(chr_indices) == 0:
            continue

        chr_positions = dense_pos[chr_indices]

        merged = merge_intervals(ivls)
        starts = np.array([s for s, e in merged], dtype=np.int64)
        ends = np.array([e for s, e in merged], dtype=np.int64)

        idx = np.searchsorted(starts, chr_positions, side='right') - 1
        valid_idx = idx >= 0
        safe_idx = np.maximum(idx, 0)
        in_interval = valid_idx & (chr_positions <= ends[safe_idx])

        grp[chr_indices[in_interval]] = 1

    return grp


# =============================================================================
# SVD header + index reader
# =============================================================================

SVD_MAGIC   = 0x67534456
SVD_VERSION = 1


def read_svd_header_and_index(svd_path: str):
    """
    Load the 32-byte header and the per-block index (28 bytes per block) from
    a compute_block_svd output file. Block data is NOT loaded.

    Returns:
        header : dict with keys version, num_blocks, block_size, total_Mt, bed_n
        index  : np.recarray with one row per block, fields:
            m_b         int32
            global_start int32
            chr         int32
            start_bp    int32
            end_bp      int32
            data_offset int64
    """
    with open(svd_path, 'rb') as f:
        hdr_bytes = f.read(32)
        if len(hdr_bytes) < 32:
            raise ValueError(f"SVD file too short: {svd_path}")

        magic, version, num_blocks, block_size = struct.unpack('<iiii', hdr_bytes[0:16])
        total_Mt, = struct.unpack('<q', hdr_bytes[16:24])
        bed_n, reserved = struct.unpack('<ii', hdr_bytes[24:32])

        if magic != SVD_MAGIC:
            raise ValueError(
                f"Bad magic in SVD file {svd_path}: "
                f"got 0x{magic:08x}, expected 0x{SVD_MAGIC:08x}"
            )
        if version != SVD_VERSION:
            raise ValueError(
                f"Unsupported SVD file version {version} (expected {SVD_VERSION})"
            )

        index_bytes = f.read(28 * num_blocks)
        if len(index_bytes) < 28 * num_blocks:
            raise ValueError(
                f"SVD file {svd_path} has truncated index "
                f"(got {len(index_bytes)} bytes, expected {28 * num_blocks})"
            )

    # Parse index via structured numpy dtype (little-endian, packed)
    index_dtype = np.dtype([
        ('m_b',          '<i4'),
        ('global_start', '<i4'),
        ('chr',          '<i4'),
        ('start_bp',     '<i4'),
        ('end_bp',       '<i4'),
        ('data_offset',  '<i8'),
    ])
    index = np.frombuffer(index_bytes, dtype=index_dtype, count=num_blocks)

    header = dict(
        version    = version,
        num_blocks = num_blocks,
        block_size = block_size,
        total_Mt   = total_Mt,
        bed_n      = bed_n,
    )
    return header, index


# =============================================================================
# Block rounding
# =============================================================================

def round_mask_to_blocks(
    dense_grp: np.ndarray,
    svd_index: np.recarray,
    total_Mt_expected: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Expand a dense mask to whole-block granularity using an SVD block index.

    A block is "touched" if any of its SNPs are currently selected (value 1).
    Every SNP in a touched block is set to 1 in the returned mask.

    Parameters
    ----------
    dense_grp : np.ndarray int8  1/2 mask, length = dense_Mt
    svd_index : structured np.recarray  from read_svd_header_and_index()
    total_Mt_expected : int  must equal dense_grp.size

    Returns
    -------
    expanded_mask    : np.ndarray int8  1/2 mask, length = dense_Mt
    selected_blocks  : np.ndarray int64 block IDs (indices into svd_index) of
                       touched blocks, sorted ascending
    """
    if len(dense_grp) != total_Mt_expected:
        raise ValueError(
            f"Dense mask length {len(dense_grp)} does not match "
            f"SVD total_Mt {total_Mt_expected}. The SVD must have been built "
            f"for the same BED as the dense BIM passed to mapping.py."
        )

    expanded = dense_grp.copy()
    is_selected = expanded == 1

    # Verify blocks tile [0, total_Mt) exactly — defensive check
    expected_cursor = 0
    for b in svd_index:
        if int(b['global_start']) != expected_cursor:
            raise ValueError(
                f"SVD block index has gap or overlap at block starting "
                f"{int(b['global_start'])}, expected {expected_cursor}"
            )
        expected_cursor += int(b['m_b'])
    if expected_cursor != total_Mt_expected:
        raise ValueError(
            f"SVD blocks cover {expected_cursor} SNPs but total_Mt = {total_Mt_expected}"
        )

    # For each block, check whether any selected SNP falls inside it;
    # if so, set all of its SNPs to 1 and record its block ID.
    touched_block_ids = []
    for block_id, b in enumerate(svd_index):
        start = int(b['global_start'])
        end   = start + int(b['m_b'])
        if is_selected[start:end].any():
            expanded[start:end] = 1
            touched_block_ids.append(block_id)

    selected_blocks = np.array(touched_block_ids, dtype=np.int64)
    return expanded, selected_blocks


def write_selected_blocks(path: str, block_ids: np.ndarray):
    """One block ID per line, 0-indexed, sorted ascending."""
    np.savetxt(path, block_ids, fmt='%d')


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Map group file from sparse to dense SNP representation, "
                    "optionally rounding up to whole SVD blocks."
    )
    parser.add_argument("grp_file",
                        help="Input group file (.txt, one value per line, "
                             "1=included, 2=excluded)")
    parser.add_argument("sparse_bim",
                        help="BIM file for sparse (880k) SNP set")
    parser.add_argument("dense_bim",
                        help="BIM file for dense (8mil) SNP set")
    parser.add_argument("--output", "-o",
                        help="Output mask file path (default: input_mapped.txt)")
    parser.add_argument("--svd-file",
                        help="Path to block_svd_*.bin for the dense BED. "
                             "If provided, the output mask is rounded up to "
                             "whole-block granularity.")
    parser.add_argument("--output-blocks",
                        help="Output path for selected_blocks.txt. "
                             "Required when --svd-file is given.")

    args = parser.parse_args()

    # Argument validation: if SVD is specified, block output path is required
    if args.svd_file and not args.output_blocks:
        parser.error("--output-blocks is required when --svd-file is given")

    # Determine output mask path
    if args.output:
        output_path = args.output
    else:
        input_path = Path(args.grp_file)
        output_path = input_path.parent / f"{input_path.stem}_mapped{input_path.suffix}"

    # -----------------------------------------------------------------
    # Sparse-to-dense mapping
    # -----------------------------------------------------------------
    print(f"Reading sparse BIM: {args.sparse_bim}")
    sparse_chr, sparse_pos = read_bim_chr_positions(args.sparse_bim)
    print(f"  Loaded {len(sparse_pos):,} entries")

    print(f"Reading group file: {args.grp_file}")
    grp = read_grp_file(args.grp_file)
    print(f"  Loaded {len(grp):,} entries")
    if len(grp) != len(sparse_pos):
        raise ValueError(
            f"Mismatch: grp has {len(grp)} entries, "
            f"sparse BIM has {len(sparse_pos)}"
        )
    n_selected = int(np.sum(grp == 1))
    print(f"  Selected (value=1): {n_selected:,}")

    print("Finding intervals of 1s...")
    intervals = find_intervals(grp, sparse_chr)
    print(f"  Found {len(intervals)} intervals")

    print("Extending intervals by 1%...")
    position_ranges = extend_intervals_to_position_ranges(intervals, sparse_chr, sparse_pos)

    print(f"Reading dense BIM: {args.dense_bim}")
    dense_chr, dense_pos = read_bim_chr_positions(args.dense_bim)
    print(f"  Loaded {len(dense_pos):,} entries")

    print("Creating dense group file...")
    dense_grp = create_dense_grp(dense_chr, dense_pos, position_ranges)
    n_dense_selected = int(np.sum(dense_grp == 1))
    print(f"  Selected in dense: {n_dense_selected:,}")
    if n_selected > 0:
        print(f"  Expansion ratio: {n_dense_selected / n_selected:.2f}x")

    # -----------------------------------------------------------------
    # Block rounding, if SVD was given
    # -----------------------------------------------------------------
    if args.svd_file:
        print(f"Loading SVD header + index: {args.svd_file}")
        header, svd_index = read_svd_header_and_index(args.svd_file)
        print(f"  version={header['version']}, num_blocks={header['num_blocks']}, "
              f"block_size={header['block_size']}, total_Mt={header['total_Mt']}, "
              f"bed_n={header['bed_n']}")

        print("Rounding mask to whole SVD blocks...")
        expanded, selected_blocks = round_mask_to_blocks(
            dense_grp, svd_index, header['total_Mt']
        )
        n_expanded = int(np.sum(expanded == 1))
        print(f"  SNPs selected before rounding : {n_dense_selected:,}")
        print(f"  SNPs selected after rounding  : {n_expanded:,}")
        print(f"  Blocks selected               : {len(selected_blocks):,} "
              f"/ {header['num_blocks']:,} "
              f"({100 * len(selected_blocks) / header['num_blocks']:.2f}%)")
        if n_dense_selected > 0:
            print(f"  Block-rounding expansion ratio: "
                  f"{n_expanded / n_dense_selected:.3f}x")

        dense_grp = expanded

        print(f"Writing selected blocks: {args.output_blocks}")
        Path(args.output_blocks).parent.mkdir(parents=True, exist_ok=True)
        write_selected_blocks(args.output_blocks, selected_blocks)

    # -----------------------------------------------------------------
    # Write final mask
    # -----------------------------------------------------------------
    print(f"Writing output mask: {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    write_grp_file(dense_grp, output_path)

    print("Done!")


if __name__ == "__main__":
    main()