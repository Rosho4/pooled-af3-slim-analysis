#!/usr/bin/env python3
"""Prepare experimental 1SSH from its original 2-chain PDB.

Examples:
  python analysis/utilities/prepare_reference.py --output-dir data/references
  python analysis/utilities/prepare_reference.py --input ~/Downloads/1SSH.pdb --output-dir data/references
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from af3_slim.references import download_1ssh, prepare_1ssh_reference


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="Existing 1SSH PDB; omit to fetch from RCSB")
    p.add_argument("--output-dir", type=Path, default=Path("data/references"))
    p.add_argument("--domain-chain", default="A")
    p.add_argument("--peptide-chain", default="B")
    p.add_argument("--redownload", action="store_true")
    args = p.parse_args()

    original = args.input or args.output_dir / "1SSH.pdb"
    if args.input is None:
        original = download_1ssh(original, overwrite=args.redownload)
    result = prepare_1ssh_reference(
        original, args.output_dir, domain_chain=args.domain_chain, peptide_chain=args.peptide_chain
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
