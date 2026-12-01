"""Prepare one equivalent target or reproduce Table 1 stratum counts."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from epic_inv.data import prepare_case


COUNTS = {("small", "dry"): (41, 13, 14), ("small", "saturated"): (6, 2, 2),
          ("medium", "dry"): (29, 10, 9), ("medium", "saturated"): (10, 3, 3),
          ("large", "dry"): (14, 5, 5), ("large", "saturated"): (20, 7, 7)}


def paper_split(catalog, seed, output):
    with catalog.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = {k: [] for k in COUNTS}
    seen = set()
    for row in rows:
        path = (catalog.parent / row["path"]).resolve()
        if path in seen or not path.is_file():
            raise ValueError(f"duplicate or missing volume: {path}")
        seen.add(path)
        groups[row["size"], row["state"]].append(path)
    rng = np.random.default_rng(seed)
    assignments = []
    for key, counts in COUNTS.items():
        group = sorted(groups[key])
        if len(group) != sum(counts):
            raise ValueError(f"{key}: Table 1 needs {sum(counts)} cases, found {len(group)}")
        rng.shuffle(group)
        splits = np.repeat(["train", "val", "test"], counts)
        assignments.extend((os.path.relpath(p, output.parent), s) for p, s in zip(group, splits))
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("path", "split"))
        writer.writerows(assignments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    case = sub.add_parser("case", help="raw archive to supervised archive")
    case.add_argument("input", type=Path)
    case.add_argument("output", type=Path)
    case.add_argument("--state", choices=("dry", "saturated"), required=True)
    split = sub.add_parser("split", help="partition exactly the six Table 1 strata")
    split.add_argument("catalog", type=Path)
    split.add_argument("output", type=Path)
    for p in (case, split):
        p.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    if args.command == "case":
        with np.load(args.input, allow_pickle=False) as raw:
            result = prepare_case(raw, args.state, args.seed)
        with args.output.open("xb") as out:
            np.savez_compressed(out, **result)
    else:
        paper_split(args.catalog, args.seed, args.output)


if __name__ == "__main__":
    main()
