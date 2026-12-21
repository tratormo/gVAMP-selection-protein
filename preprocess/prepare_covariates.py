#!/usr/bin/env python3
"""Check a covariate table and write it in the form the pipeline reads.

    python preprocess/prepare_covariates.py --cov covariates.cov --fam panel.fam --out covariates_noheader.cov

Input: a table separated by tabs or blanks with one header line; the first two columns are FID and IID, the others
are the covariates (numbers only: code categories as 0/1 indicator columns beforehand).

Output: the same table without the header line, restricted to the people of the .fam file and in its order, columns
separated by one blank: "FID IID c1 c2 ...". This is the file to name as COV_BASE_RAW_FILE in the paths file. The
pipeline splits it into train/validation/test files and removes the two ID columns; the solver then reads every
entry as a number, which is why a header line, a missing value or a text entry is not allowed.

With --header the header line is kept and the columns are separated by tabs. This is the form the XGBoost script
reads (one file per split: give the .fam file of the split).

The script stops with a message if a person of the .fam file is missing or listed twice, or if an entry is not a
finite number. It prints the number of covariate columns: set C to it in the pipeline config.
"""
import argparse
import math
import sys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cov", required=True, help="covariate table with a header line; first columns FID and IID")
    ap.add_argument("--fam", required=True, help=".fam file of the genotypes (defines the people and their order)")
    ap.add_argument("--out", required=True, help="output file")
    ap.add_argument("--header", action="store_true", help="keep the header line and separate columns by tabs")
    args = ap.parse_args()

    with open(args.fam) as fh:
        people = [tuple(line.split()[:2]) for line in fh if line.strip()]
    if len(set(people)) != len(people):
        sys.exit(f"ERROR: {args.fam} lists a person twice")

    rows = {}
    with open(args.cov) as fh:
        header = fh.readline().split()
        if len(header) < 3 or header[0].lstrip("#").upper() != "FID" or header[1].upper() != "IID":
            sys.exit(f"ERROR: {args.cov}: the first line must be a header starting with FID IID")
        names = header[2:]
        for ln, line in enumerate(fh, 2):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != len(header):
                sys.exit(f"ERROR: {args.cov} line {ln}: {len(parts)} columns, the header has {len(header)}")
            key = (parts[0], parts[1])
            if key in rows:
                sys.exit(f"ERROR: {args.cov} line {ln}: {key[0]} {key[1]} is listed twice")
            for name, value in zip(names, parts[2:]):
                try:
                    ok = math.isfinite(float(value))
                except ValueError:
                    ok = False
                if not ok:
                    sys.exit(f"ERROR: {args.cov} line {ln}, column {name}: '{value}' is not a finite number")
            rows[key] = parts

    missing = [p for p in people if p not in rows]
    if missing:
        sys.exit(f"ERROR: {len(missing)} of {len(people)} people of {args.fam} have no covariate row "
                 f"(first: {missing[0][0]} {missing[0][1]})")

    constant = [name for j, name in enumerate(names, 2) if len({rows[p][j] for p in people}) == 1]
    sep = "\t" if args.header else " "
    with open(args.out, "w") as fh:
        if args.header:
            fh.write(sep.join(["FID", "IID"] + names) + "\n")
        for p in people:
            fh.write(sep.join(rows[p]) + "\n")

    print(f"people: {len(people)} (of {len(rows)} in the table), covariate columns: C = {len(names)}")
    print(f"columns: {' '.join(names)}")
    if constant:
        print(f"WARNING: constant column(s): {' '.join(constant)}")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
