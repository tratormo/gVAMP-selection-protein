#!/usr/bin/env python3
"""
Filter a block-SVD file to a subset of its blocks (selected_blocks.txt),
producing a new SVD file whose coordinate system matches an extracted BED.

Inputs
------
--full-svd      : path to the full block-SVD (built on the unsplit large BED)
--selected-blocks: path to selected_blocks.txt (one block ID per line,
                   0-indexed in the full SVD)
--full-bim      : BIM file of the full BED the SVD was built on
--filtered-bim  : BIM file of the extracted BED
                   (produced by `plink --extract` inside grp_mapping.sh)
--output        : path for the filtered SVD file

Output
------
A new block-SVD file whose blocks are a subset of the full SVD's blocks,
with:
  * block IDs renumbered 0..n-1 in selection order
  * global_start values referring to indices in the extracted BED
    (cumulative sum of m_b over selected blocks)
  * total_Mt and bed_n updated for the filtered BED
  * per-block data copied byte-for-byte from the full SVD (no eigendecomp
    is recomputed — V and evals are the same since the underlying block
    standardization is unchanged)
  * data_offset values relaid out for the new compact file

Validation
----------
Checks that the SNP IDs in the extracted BED's BIM match those implied by
concatenating the selected blocks' SNPs in order. If they don't, the
extracted BED and the SVD are in inconsistent coordinate systems and the
rotation inside VAMP would be wrong.
"""

import argparse
import struct
import sys
import numpy as np
from pathlib import Path


SVD_MAGIC   = 0x67534456
SVD_VERSION = 1

HEADER_BYTES       = 32
INDEX_ENTRY_BYTES  = 28


# =============================================================================
# SVD header / index I/O
# =============================================================================

def read_svd_header_and_index(svd_path: str):
    """Load header and index (no block data) from a block-SVD file."""
    with open(svd_path, 'rb') as f:
        hdr = f.read(HEADER_BYTES)
        if len(hdr) < HEADER_BYTES:
            raise ValueError(f"SVD file too short: {svd_path}")

        magic, version, num_blocks, block_size = struct.unpack('<iiii', hdr[0:16])
        total_Mt, = struct.unpack('<q', hdr[16:24])
        bed_n, reserved = struct.unpack('<ii', hdr[24:32])

        if magic != SVD_MAGIC:
            raise ValueError(
                f"Bad magic in {svd_path}: 0x{magic:08x}, expected 0x{SVD_MAGIC:08x}"
            )
        if version != SVD_VERSION:
            raise ValueError(f"Unsupported SVD version {version} in {svd_path}")

        index_bytes = f.read(INDEX_ENTRY_BYTES * num_blocks)
        if len(index_bytes) < INDEX_ENTRY_BYTES * num_blocks:
            raise ValueError(f"Truncated index in {svd_path}")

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


def read_selected_blocks(path: str) -> np.ndarray:
    """One integer per line, 0-indexed block IDs."""
    ids = np.loadtxt(path, dtype=np.int64, ndmin=1)
    if ids.ndim != 1:
        raise ValueError(f"Expected 1-D list of block IDs in {path}")
    # Must be sorted ascending and unique
    if not np.all(np.diff(ids) > 0):
        raise ValueError(
            f"selected_blocks.txt ({path}) is not strictly ascending. "
            f"Sort + dedupe before passing to the filter."
        )
    return ids


def read_bim_snp_ids(bim_path: str) -> list[str]:
    """Return the SNP ID column (column 2) from a BIM file, one per row."""
    snp_ids = []
    with open(bim_path, 'r') as f:
        for line in f:
            parts = line.split(None, 3)
            if len(parts) < 2:
                raise ValueError(f"Malformed BIM line in {bim_path}: {line!r}")
            snp_ids.append(parts[1])
    return snp_ids


# =============================================================================
# Validation — extracted BED's BIM must match the selected blocks' SNP IDs
# =============================================================================

def validate_bim_alignment(full_bim_path: str,
                           filtered_bim_path: str,
                           selected_blocks_index: np.ndarray,
                           filtered_total_Mt: int):
    """
    Check that the filtered BIM equals the concatenation of the selected
    blocks' SNP IDs from the full BIM.

    Raises ValueError if mismatched — the filtered BED and the filtered SVD
    would be in inconsistent coordinates, making VAMP's rotation wrong.
    """
    full_ids     = read_bim_snp_ids(full_bim_path)
    filtered_ids = read_bim_snp_ids(filtered_bim_path)

    if len(filtered_ids) != filtered_total_Mt:
        raise ValueError(
            f"Filtered BIM has {len(filtered_ids)} rows but selected blocks "
            f"imply {filtered_total_Mt} SNPs. BED extraction is out of sync "
            f"with the block selection."
        )

    # Build expected concatenation
    cursor = 0
    for b in selected_blocks_index:
        gs = int(b['global_start'])
        m  = int(b['m_b'])
        block_ids = full_ids[gs : gs + m]
        expected_ids_here = block_ids
        # Compare against filtered_ids[cursor : cursor + m]
        filt_here = filtered_ids[cursor : cursor + m]
        if filt_here != expected_ids_here:
            # Find first mismatch for a useful error
            for k, (e, f_) in enumerate(zip(expected_ids_here, filt_here)):
                if e != f_:
                    raise ValueError(
                        f"BIM mismatch: at filtered row {cursor + k} "
                        f"(block global_start={gs}, offset {k} within block), "
                        f"expected SNP ID '{e}' but filtered BIM has '{f_}'. "
                        f"This indicates the extracted BED's row order does "
                        f"not match the selected block ordering."
                    )
        cursor += m

    if cursor != filtered_total_Mt:
        raise ValueError(
            f"Block-count bookkeeping error: cursor ended at {cursor}, "
            f"expected {filtered_total_Mt}."
        )


# =============================================================================
# Main filter
# =============================================================================

def filter_svd(full_svd_path: str,
               selected_blocks_path: str,
               full_bim_path: str,
               filtered_bim_path: str,
               output_path: str):

    # --- Load full SVD header + index ---
    print(f"Reading full SVD header + index: {full_svd_path}")
    header, full_index = read_svd_header_and_index(full_svd_path)
    print(f"  version={header['version']}, num_blocks={header['num_blocks']}, "
          f"block_size={header['block_size']}, total_Mt={header['total_Mt']}, "
          f"bed_n={header['bed_n']}")

    # --- Load selected block IDs ---
    print(f"Reading selected blocks: {selected_blocks_path}")
    selected_ids = read_selected_blocks(selected_blocks_path)
    print(f"  {len(selected_ids):,} blocks selected")

    if selected_ids[0] < 0 or selected_ids[-1] >= header['num_blocks']:
        raise ValueError(
            f"Block IDs out of range [0, {header['num_blocks']}): "
            f"min={selected_ids[0]}, max={selected_ids[-1]}"
        )

    selected_index = full_index[selected_ids]
    filtered_total_Mt = int(selected_index['m_b'].sum())
    print(f"  Total SNPs in selected blocks: {filtered_total_Mt:,}")

    # --- Validate against the filtered BED's BIM ---
    print(f"Validating BIM alignment...")
    print(f"  full BIM    : {full_bim_path}")
    print(f"  filtered BIM: {filtered_bim_path}")
    validate_bim_alignment(full_bim_path, filtered_bim_path,
                           selected_index, filtered_total_Mt)
    print(f"  BIM alignment OK — filtered BED row order matches block selection.")

    # --- Compute new data offsets in the filtered layout ---
    n_sel_blocks = len(selected_ids)
    new_index = np.empty(n_sel_blocks, dtype=full_index.dtype)

    cursor_Mt     = 0       # running global_start in the filtered coordinate
    cursor_bytes  = HEADER_BYTES + n_sel_blocks * INDEX_ENTRY_BYTES

    for i, b in enumerate(selected_index):
        m_b = int(b['m_b'])
        new_index[i]['m_b']          = m_b
        new_index[i]['global_start'] = cursor_Mt
        new_index[i]['chr']          = int(b['chr'])
        new_index[i]['start_bp']     = int(b['start_bp'])
        new_index[i]['end_bp']       = int(b['end_bp'])
        new_index[i]['data_offset']  = cursor_bytes
        cursor_Mt    += m_b
        cursor_bytes += m_b * 8 + m_b * m_b * 8  # evals + V

    total_output_bytes = cursor_bytes

    # --- Write the filtered SVD ---
    print(f"Writing filtered SVD: {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(full_svd_path, 'rb') as full_f, \
         open(output_path, 'wb') as out_f:

        # Header: 4 × int32 + int64 + 2 × int32 = 32 bytes
        out_f.write(struct.pack('<iiii', SVD_MAGIC, SVD_VERSION,
                                n_sel_blocks, header['block_size']))
        out_f.write(struct.pack('<q', filtered_total_Mt))
        out_f.write(struct.pack('<ii', header['bed_n'], 0))   # bed_n unchanged
        assert out_f.tell() == HEADER_BYTES

        # Index entries
        for i in range(n_sel_blocks):
            b = new_index[i]
            out_f.write(struct.pack('<iiiii',
                int(b['m_b']),
                int(b['global_start']),
                int(b['chr']),
                int(b['start_bp']),
                int(b['end_bp']),
            ))
            out_f.write(struct.pack('<q', int(b['data_offset'])))
        assert out_f.tell() == HEADER_BYTES + n_sel_blocks * INDEX_ENTRY_BYTES

        # Block data: copy evals + V block-by-block from the full SVD.
        # Each selected block's data is a contiguous (8*m_b + 8*m_b²)-byte run
        # in the full SVD starting at full_index['data_offset'].
        for i, src_block in enumerate(selected_index):
            m_b    = int(src_block['m_b'])
            src_off = int(src_block['data_offset'])
            payload_bytes = m_b * 8 + m_b * m_b * 8

            full_f.seek(src_off)
            payload = full_f.read(payload_bytes)
            if len(payload) != payload_bytes:
                raise ValueError(
                    f"Short read at source block {int(selected_ids[i])}: "
                    f"got {len(payload)} bytes, expected {payload_bytes}"
                )

            dst_off = int(new_index[i]['data_offset'])
            assert out_f.tell() == dst_off, (
                f"layout error: expected to be at offset {dst_off} "
                f"but am at {out_f.tell()}"
            )
            out_f.write(payload)

    final_size = Path(output_path).stat().st_size
    if final_size != total_output_bytes:
        raise ValueError(
            f"Output file size {final_size} != expected {total_output_bytes}"
        )

    print(f"  Filtered SVD written: {output_path}")
    print(f"  File size            : {final_size:,} bytes")
    print(f"  Blocks               : {n_sel_blocks:,} (of {header['num_blocks']:,} in full)")
    print(f"  total_Mt             : {filtered_total_Mt:,}")
    print(f"  bed_n                : {header['bed_n']:,} (unchanged)")


# =============================================================================
# CLI
# =============================================================================

def main():
    p = argparse.ArgumentParser(
        description="Filter a block-SVD to a subset of blocks, renumbering "
                    "IDs and coordinates to match an extracted BED."
    )
    p.add_argument("--full-svd",         required=True)
    p.add_argument("--selected-blocks",  required=True)
    p.add_argument("--full-bim",         required=True,
                   help="BIM of the full BED the SVD was built on")
    p.add_argument("--filtered-bim",     required=True,
                   help="BIM of the extracted BED (grp_mapping output)")
    p.add_argument("--output",           required=True)
    args = p.parse_args()

    try:
        filter_svd(args.full_svd,
                   args.selected_blocks,
                   args.full_bim,
                   args.filtered_bim,
                   args.output)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()