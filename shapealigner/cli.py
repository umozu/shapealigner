"""Command line: an ensemble file in, a template file in, poses out."""
from __future__ import annotations

import argparse
import sys

from .align import Parameters, align
from .io import read_conformers, read_template, write_poses


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="shapealigner",
        description="Align a query conformer ensemble onto a template molecule.")
    ap.add_argument("--conformers", required=True,
                    help="multi-conformer SD file for the query")
    ap.add_argument("--template", required=True,
                    help="SD file holding the template molecule")
    ap.add_argument("--out", required=True, help="SD file to write poses to")
    ap.add_argument("--distance-tolerance", type=float, default=1.0,
                    help="Angstrom, how closely matched pairs must agree")
    ap.add_argument("--likeness-cutoff", type=float, default=1.5,
                    help="how chemically alike two atoms must be to pair")
    ap.add_argument("--min-clique-size", type=int, default=4)
    ap.add_argument("--cliques-per-conformer", type=int, default=16)
    ap.add_argument("--node-cap", type=int, default=400)
    ap.add_argument("--clique-cap", type=int, default=1_000_000)
    ap.add_argument("--time-budget", type=float, default=5.0,
                    help="seconds per conformer for clique enumeration")
    ap.add_argument("--color-weight", type=float, default=0.5)
    a = ap.parse_args(argv)

    conformers = read_conformers(a.conformers)
    template = read_template(a.template)
    params = Parameters(
        distance_tolerance=a.distance_tolerance,
        likeness_cutoff=a.likeness_cutoff,
        min_clique_size=a.min_clique_size,
        cliques_per_conformer=a.cliques_per_conformer,
        node_cap=a.node_cap,
        clique_cap=a.clique_cap,
        time_budget_s=a.time_budget,
        color_weight=a.color_weight,
    )

    result = align(template, conformers, params)
    if result.best is None:
        print("no pose found: no clique reached the minimum size", file=sys.stderr)
        return 1

    # Every candidate pose is written in descending score order, so the first record is
    # the selected pose and the rest are available for inspection.
    chosen = sorted(result.poses, key=lambda p: -p.score)
    n = write_poses(a.out, conformers[0],
                    [p.coordinates for p in chosen], [p.score for p in chosen])

    b = result.best
    print(f"conformers read      : {len(conformers)}")
    print(f"candidate poses      : {len(result.poses)}")
    print(f"best score           : {b.score:.6f}")
    print(f"from conformer       : {b.conformer_index + 1} of {len(conformers)}")
    print(f"matched atom pairs   : {len(b.matched_pairs)}")
    print(f"poses written        : {n} -> {a.out}")
    if any(c["time_budget_hit"] for c in result.per_conformer):
        print("note: the time budget was reached on at least one conformer, so its "
              "clique list is incomplete", file=sys.stderr)
    if any(c["node_cap_hit"] for c in result.per_conformer):
        print("note: the node cap was reached on at least one conformer", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
