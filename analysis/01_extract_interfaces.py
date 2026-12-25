#!/usr/bin/env python3
"""CLI: full thesis v5 geometry and filtering on one pre-extracted protein pair."""
import argparse
from pathlib import Path
from af3_slim.config import load_config, extraction_kwargs
from af3_slim.pipeline import analyze_pdb_v5
from af3_slim.io import save_json, save_fasta, print_human_readable_summary

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdb", type=Path, required=True, help="Two-chain AF3-derived protein-pair PDB")
    p.add_argument("--config", type=Path, default=Path("configs/sh3.yaml"))
    p.add_argument("--ss", type=Path, required=True, help="PyDSSP per-model .ss.csv file, or SS table directory")
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = p.parse_args()
    cfg = load_config(args.config)
    kwargs = extraction_kwargs(cfg, args.ss)
    result = analyze_pdb_v5(args.pdb, cfg["annotations"], **kwargs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(result, args.output_dir / f"{args.pdb.stem}.domain_segments.json")
    save_fasta(result, args.output_dir / f"{args.pdb.stem}.domain_segments.fasta")
    print_human_readable_summary(result)
    print(f"\nOutputs: {args.output_dir.resolve()}")

if __name__ == "__main__":
    main()
