#!/usr/bin/env python3
"""Create the full peptide-localization table from transformed PDBs.

One row per explicitly identified candidate hit; never infer CSV matching from
multi-model PDB row order. `hit_id` must be unique; paths must be explicit.

Manifest required columns: hit_id, transformed_peptide_pdb.
Optional columns: model_name, window_start, window_end, has_sh3_like_motif, etc.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from af3_slim.localization import peptide_localization


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference-peptide", type=Path, required=True)
    parser.add_argument("--reference-chain", default="P")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=8.0)
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest)
    required = {"hit_id", "transformed_peptide_pdb"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    if manifest["hit_id"].isna().any() or manifest["hit_id"].duplicated().any():
        raise ValueError("hit_id must be non-null and unique: never use row position to match peptides")
    outputs = []
    for _, hit in manifest.iterrows():
        peptide = Path(str(hit["transformed_peptide_pdb"]))
        if not peptide.is_absolute():
            peptide = args.manifest.parent / peptide
        if not peptide.is_file():
            raise FileNotFoundError(f"Transformed peptide missing for {hit['hit_id']}: {peptide}")
        localization = peptide_localization(peptide, args.reference_peptide,
                                            reference_chain=args.reference_chain,
                                            threshold_angstrom=args.threshold)
        record = hit.to_dict()
        record.update(localization)
        outputs.append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(outputs).to_csv(args.output, index=False)
    print(f"Saved {len(outputs)} peptide localization rows to {args.output}")


if __name__ == "__main__":
    main()
