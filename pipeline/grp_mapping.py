#!/usr/bin/env python3
"""
Extract SNP IDs from a bed file based on group assignments.
Supports individual groups and range specifications (e.g., 5-9).
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os

def parse_group_specification(group_specs):
    """
    Parse group specifications that can include individual numbers and ranges.
    
    Parameters:
    -----------
    group_specs : list
        List of strings, each can be a single number (e.g., "5") or a range (e.g., "8-10")
    
    Returns:
    --------
    list : Sorted list of unique group numbers
    
    Examples:
    ---------
    >>> parse_group_specification(["5", "8-10", "12-15", "16"])
    [5, 8, 9, 10, 12, 13, 14, 15, 16]
    
    >>> parse_group_specification(["1", "3-5", "3", "7"])
    [1, 3, 4, 5, 7]
    """
    groups = set()
    
    for spec in group_specs:
        spec = spec.strip()
        
        # Check if it's a range (contains '-')
        if '-' in spec:
            # Handle negative numbers: only split on '-' that's not at the start
            parts = spec.split('-')
            
            # Handle cases like "-5--2" (range from -5 to -2)
            if spec.startswith('-'):
                # Negative start number
                if len(parts) >= 3:
                    start = -int(parts[1])
                    if len(parts) == 3:
                        # Format: -a-b where b is positive
                        end = int(parts[2])
                    else:
                        # Format: -a--b where b is negative
                        end = -int(parts[3])
                else:
                    raise ValueError(f"Invalid range specification: {spec}")
            else:
                # Positive start number
                if len(parts) == 2:
                    start = int(parts[0])
                    end = int(parts[1])
                elif len(parts) == 3 and parts[1] == '':
                    # Format: a--b where b is negative
                    start = int(parts[0])
                    end = -int(parts[2])
                else:
                    raise ValueError(f"Invalid range specification: {spec}")
            
            # Ensure start <= end
            if start > end:
                raise ValueError(f"Invalid range: start ({start}) is greater than end ({end}) in '{spec}'")
            
            # Add all numbers in the range (inclusive)
            for num in range(start, end + 1):
                groups.add(num)
        else:
            # Single number
            try:
                groups.add(int(spec))
            except ValueError:
                raise ValueError(f"Invalid group number: {spec}")
    
    return sorted(list(groups))

def read_bim_file(bed_prefix):
    """
    Read the .bim file associated with a .bed file to get SNP information.
    .bim format: chromosome, SNP ID, position in morgans, base-pair coordinate, allele 1, allele 2
    """
    bim_file = bed_prefix + '.bim'
    
    try:
        # Read bim file (tab or space delimited, no header)
        bim_data = pd.read_csv(bim_file, sep='\s+', header=None,
                               names=['chr', 'snp_id', 'pos_morgan', 'pos_bp', 'a1', 'a2'])
        return bim_data
    except FileNotFoundError:
        print(f"Error: Could not find .bim file: {bim_file}")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading .bim file: {e}")
        sys.exit(1)

def read_group_file(group_file):
    """
    Read the group assignment file where each line contains an integer.
    Returns a numpy array of group assignments.
    """
    try:
        groups = []
        with open(group_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:  # Skip empty lines
                    groups.append(int(line))
        return np.array(groups)
    except FileNotFoundError:
        print(f"Error: Could not find group file: {group_file}")
        sys.exit(1)
    except ValueError as e:
        print(f"Error: Invalid integer in group file: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading group file: {e}")
        sys.exit(1)

def extract_snps_by_group(bed_prefix, group_file, target_groups, 
                          output_dir, output_filename,
                          group_output_dir, group_output_filename):
    """
    Extract SNP IDs that belong to specified groups.
    
    Parameters:
    -----------
    bed_prefix : str
        Path to bed file without the .bed extension
    group_file : str
        Path to text file with group assignments (one integer per line)
    target_groups : list
        List of group numbers to extract
    output_dir : str
        Directory for SNP IDs output file
    output_filename : str
        Filename for SNP IDs output
    group_output_dir : str
        Directory for group assignments output file
    group_output_filename : str
        Filename for group assignments output
    """
    
    # Read the bim file to get SNP information
    print(f"Reading .bim file from {bed_prefix}.bim...")
    bim_data = read_bim_file(bed_prefix)
    n_snps = len(bim_data)
    print(f"Found {n_snps} SNPs in .bim file")
    
    # Read group assignments
    print(f"Reading group assignments from {group_file}...")
    groups = read_group_file(group_file)
    print(f"Found {len(groups)} group assignments")
    
    # Check that the number of groups matches the number of SNPs
    if len(groups) != n_snps:
        print(f"Error: Number of group assignments ({len(groups)}) does not match number of SNPs ({n_snps})")
        sys.exit(1)
    
    # Find indices where group is in target_groups
    print(f"Extracting SNPs from groups: {sorted(target_groups)}")
    mask = np.isin(groups, target_groups)
    n_selected = np.sum(mask)
    print(f"Found {n_selected} SNPs belonging to specified groups")
    
    # Extract SNP IDs
    selected_snp_ids = bim_data.loc[mask, 'snp_id']
    
    # Extract corresponding group assignments
    selected_groups = groups[mask]
    
    # Create output directories if they don't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(group_output_dir).mkdir(parents=True, exist_ok=True)
    
    # Write SNP IDs
    output_file = Path(output_dir) / output_filename
    print(f"Writing {n_selected} SNP IDs to {output_file}...")
    with open(output_file, 'w') as f:
        for snp_id in selected_snp_ids:
            f.write(f"{snp_id}\n")
    
    # Write group assignments
    group_output_file = Path(group_output_dir) / group_output_filename
    print(f"Writing {n_selected} group assignments to {group_output_file}...")
    with open(group_output_file, 'w') as f:
        for group in selected_groups:
            f.write(f"{group}\n")
    
    print(f"Successfully wrote SNP IDs to {output_file}")
    print(f"Successfully wrote group assignments to {group_output_file}")
    print(f"You can now use this file with plink --extract {output_file}")
    
    return n_selected

def main():
    parser = argparse.ArgumentParser(
        description='Extract SNP IDs from a bed file based on group assignments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    # Extract groups 1, 2, and 3
    python grp_mapping.py \\
        --bed-prefix /path/to/data \\
        --group-file groups.txt \\
        --groups 1 2 3 \\
        --output-dir /path/to/output \\
        --output-filename selected_snps.txt \\
        --group-output-dir /path/to/group_output \\
        --group-output-filename selected_groups.txt
    
    # Extract groups using ranges
    python grp_mapping.py \\
        --bed-prefix /path/to/data \\
        --group-file groups.txt \\
        --groups 5 8-10 12-15 16 \\
        --output-dir /path/to/output \\
        --output-filename selected_snps.txt \\
        --group-output-dir /path/to/group_output \\
        --group-output-filename selected_groups.txt
    
    # Mixed specification with potential duplicates (will be deduplicated)
    python grp_mapping.py \\
        --bed-prefix /path/to/data \\
        --group-file groups.txt \\
        --groups 1-5 3 7-10 9 \\
        --output-dir /path/to/output \\
        --output-filename selected_snps.txt \\
        --group-output-dir /path/to/group_output \\
        --group-output-filename selected_groups.txt
        
The output file can then be used with plink:
    plink --bfile /path/to/data --extract selected_snps.txt --make-bed --out filtered_data
        """
    )
    
    parser.add_argument('--bed-prefix', required=True,
                        help='Path to bed file without .bed extension (expects .bed, .bim, .fam files)')
    parser.add_argument('--group-file', required=True,
                        help='Path to text file with group assignments (one integer per line)')
    parser.add_argument('--groups', nargs='+', required=True,
                        help='Group numbers to extract. Can be individual numbers (e.g., 5) or ranges (e.g., 8-10). Multiple specifications allowed.')
    parser.add_argument('--output-dir', required=True,
                        help='Output directory for SNP IDs file')
    parser.add_argument('--output-filename', required=True,
                        help='Output filename for SNP IDs')
    parser.add_argument('--group-output-dir', required=True,
                        help='Output directory for group assignments file')
    parser.add_argument('--group-output-filename', required=True,
                        help='Output filename for group assignments of selected SNPs')
    
    args = parser.parse_args()
    
    # Remove .bed extension if provided
    bed_prefix = args.bed_prefix
    if bed_prefix.endswith('.bed'):
        bed_prefix = bed_prefix[:-4]
    
    # Parse group specifications
    try:
        target_groups = parse_group_specification(args.groups)
        print(f"Parsed group specification: {target_groups}")
    except ValueError as e:
        print(f"Error parsing group specification: {e}")
        sys.exit(1)
    
    # Run extraction
    n_selected = extract_snps_by_group(
        bed_prefix=bed_prefix,
        group_file=args.group_file,
        target_groups=target_groups,
        output_dir=args.output_dir,
        output_filename=args.output_filename,
        group_output_dir=args.group_output_dir,
        group_output_filename=args.group_output_filename
    )
    
    # Create full paths for display
    output_path = Path(args.output_dir) / args.output_filename
    group_output_path = Path(args.group_output_dir) / args.group_output_filename
    
    print("\n" + "="*60)
    print(f"Extraction complete!")
    print(f"Selected {n_selected} SNPs from {len(target_groups)} unique groups")
    print(f"Groups: {target_groups}")
    print(f"Output written to: {output_path}")
    print(f"Group assignments written to: {group_output_path}")
    print("="*60)

if __name__ == '__main__':
    main()