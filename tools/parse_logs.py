#!/usr/bin/env python3
"""Parse gVAMP result log files and query model selection results."""

import re
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Result:
    filepath: str
    val_r2: float
    test_r2: float
    test_r2_corr: float
    iteration: int
    estimator: str
    covariate_effects: list[float]


_PATTERN = re.compile(
    r"Best validation R2 = ([\d.e+-]+) at iteration (\d+) using (\S+)\s*\n"
    r"Corresponding test R2 = ([\d.e+-]+)\s*\n"
    r"Corresponding test R2_corr = ([\d.e+-]+)\s*\n"
    r"(?:Covariate effects at best iteration: ([^\n]*))?"  # optional
)

def parse_log(filepath: str) -> Result | None:
    try:
        m = _PATTERN.search(Path(filepath).read_text())
    except Exception:
        return None
    if not m:
        return None
    return Result(
        filepath=str(filepath),
        val_r2=float(m[1]), iteration=int(m[2]), estimator=m[3],
        test_r2=float(m[4]), test_r2_corr=float(m[5]),
        covariate_effects=[float(x) for x in m[6].split(", ")] if m[6] else [],
    )


def load_all(log_dir: str) -> list[Result]:
    results = [r for f in sorted(Path(log_dir).rglob("*")) if f.is_file() and (r := parse_log(f))]
    print(f"Loaded {len(results)} results from {log_dir}")
    return results


def best(results: list[Result]) -> Result:
    return max(results, key=lambda r: r.val_r2)


def query(results: list[Result], name: str) -> Result | None:
    return next((r for r in results if name in r.filepath), None)


def print_result(r: Result):
    print(f"  File:      {r.filepath}\n  Val R2:    {r.val_r2}\n  Test R2:   {r.test_r2}"
          f"\n  Test R2c:  {r.test_r2_corr}\n  Iter:      {r.iteration}\n  Est:       {r.estimator}")


if __name__ == "__main__":
    log_dir = sys.argv[1]
    results = load_all(log_dir)
    if not results:
        sys.exit("No results found.")

    if len(sys.argv) > 2:
        r = query(results, sys.argv[2])
        if r:
            print_result(r)
        else:
            print(f"No match for '{sys.argv[2]}'")
    else:
        print("=== Best (val R2) ===")
        print_result(best(results))
        print(f"\n=== Top 10 ===")
        for r in sorted(results, key=lambda r: r.val_r2, reverse=True)[:10]:
            print(f"  {Path(r.filepath).name:<50} val={r.val_r2:.6f}  test={r.test_r2:.6f}  iter={r.iteration}")