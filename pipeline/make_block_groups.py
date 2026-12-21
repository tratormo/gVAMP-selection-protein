#!/usr/bin/env python3
"""
Generate a .grp file (one group index per SNP) by partitioning consecutive
SVD blocks into k_groups groups, as evenly as possible.

Convention: 1 <= k_groups <= num_blocks.
  - k_groups = 1            -> all blocks in a single group
  - k_groups = num_blocks   -> one block per group
  - Out-of-range values are clamped (with a warning) to [1, num_blocks].

The first `remainder = num_blocks % k_groups` groups get one extra block
so every group differs in size by at most 1.

Also writes a sidecar .K file containing the (final, post-clamp) number of groups.

Usage:
    python make_block_groups.py \
        --svd-file <path> \
        --k-groups <int> \
        --output <path>     # also writes <path>.K
"""

import argparse
import struct
import sys
import numpy as np

SVD_MAGIC   = 0x67534456
SVD_VERSION = 1


def read_svd_header_and_index(svd_path):
    with open(svd_path, 'rb') as f:
        hdr = f.read(32)
        if len(hdr) < 32:
            raise ValueError(f"SVD file too short: {svd_path}")
        magic, version, num_blocks, block_size = struct.unpack('<iiii', hdr[0:16])
        total_Mt, = struct.unpack('<q', hdr[16:24])
        bed_n, _ = struct.unpack('<ii', hdr[24:32])
        if magic != SVD_MAGIC:
            raise ValueError(f"bad magic in SVD: 0x{magic:08x}")
        if version != SVD_VERSION:
            raise ValueError(f"unsupported SVD version {version}")

        index_dtype = np.dtype([
            ('m_b',          '<i4'),
            ('global_start', '<i4'),
            ('chr',          '<i4'),
            ('start_bp',     '<i4'),
            ('end_bp',       '<i4'),
            ('data_offset',  '<i8'),
        ])
        index_bytes = f.read(28 * num_blocks)
        index = np.frombuffer(index_bytes, dtype=index_dtype, count=num_blocks)

    return num_blocks, total_Mt, index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--svd-file", required=True)
    p.add_argument("--k-groups", type=int, required=True,
                   help="Number of groups (1 <= k <= num_blocks). "
                        "Out-of-range values are clamped with a warning.")
    p.add_argument("--output", required=True,
                   help="Path for .grp file; sidecar .K will also be written")
    args = p.parse_args()

    num_blocks, total_Mt, index = read_svd_header_and_index(args.svd_file)
    print(f"SVD: num_blocks={num_blocks}, total_Mt={total_Mt}")

    # Clamp k_groups into [1, num_blocks]
    k_req = args.k_groups
    if k_req < 1:
        print(f"WARNING: --k-groups={k_req} < 1, clamping to 1",
              file=sys.stderr)
        n_groups = 1
    elif k_req > num_blocks:
        print(f"WARNING: --k-groups={k_req} > num_blocks={num_blocks}, "
              f"clamping to {num_blocks}", file=sys.stderr)
        n_groups = num_blocks
    else:
        n_groups = k_req

    print(f"k_groups={k_req} -> n_groups={n_groups} (num_blocks={num_blocks})")

    # Even partition: first `remainder` groups get base+1 blocks, rest get base.
    base      = num_blocks // n_groups
    remainder = num_blocks %  n_groups

    block_to_group = np.empty(num_blocks, dtype=np.int32)
    b = 0
    for g in range(n_groups):
        size_g = base + (1 if g < remainder else 0)
        block_to_group[b : b + size_g] = g
        b += size_g
    assert b == num_blocks

    # SNP-level group assignment
    group_per_snp = np.empty(total_Mt, dtype=np.int32)
    for b in range(num_blocks):
        gs  = int(index[b]['global_start'])
        m_b = int(index[b]['m_b'])
        group_per_snp[gs : gs + m_b] = block_to_group[b]

    assert group_per_snp.min() == 0
    assert group_per_snp.max() == n_groups - 1

    np.savetxt(args.output, group_per_snp, fmt='%d')
    print(f"Wrote {total_Mt} group assignments to {args.output}")

    # Per-group summary
    print("Group summary:")
    for g in range(n_groups):
        n_snps_in_group   = int((group_per_snp == g).sum())
        n_blocks_in_group = int((block_to_group == g).sum())
        print(f"  group {g}: {n_blocks_in_group} blocks, {n_snps_in_group} SNPs")

    # Sidecar K file
    sidecar = args.output + ".K"
    with open(sidecar, "w") as f:
        f.write(f"{n_groups}\n")
    print(f"Wrote K={n_groups} to {sidecar}")


if __name__ == "__main__":
    main()