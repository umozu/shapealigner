"""Align one query ensemble to one template with rigid ShapeAligner Clique."""

import argparse
import json

import torch

from . import align, export, load_inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True)
    parser.add_argument("--conformers", required=True)
    parser.add_argument("--mode", choices=("j04", "v1"), default="j04")
    parser.add_argument("--out", required=True, help="new directory")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    template, conformers = load_inputs(args.template, args.conformers)
    result = align(template, conformers, mode=args.mode)
    export(result, args.out)
    print(json.dumps(result.trace, allow_nan=False))
    return {"ok": 0, "no_clique": 2, "nonconverged": 3}[result.trace["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
