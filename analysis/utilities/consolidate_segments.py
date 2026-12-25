#!/usr/bin/env python3
"""Consolidate domain extraction JSONs to a single segment-level CSV."""
import argparse
import json
from pathlib import Path
import pandas as pd

def consolidate(input_dir: Path) -> pd.DataFrame:
    rows=[]
    for path in sorted(input_dir.glob("*.json")):
        obj=json.loads(path.read_text())
        for domain in obj.get("domain_analyses", []):
            for seg in domain.get("candidate_segments", []):
                rows.append({
                    "source_json": path.name,
                    "model_name": obj["model_name"],
                    "domain_protein_id": domain["domain_protein_id"],
                    "partner_protein_id": domain["partner_protein_id"],
                    "domain_index": domain["domain_index"],
                    "domain_label": domain["domain_label"],
                    **seg,
                })
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args=p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df=consolidate(args.json_dir)
    df.to_csv(args.output,index=False)
    print(f"Wrote {len(df)} segments to {args.output}")

if __name__=="__main__":
    main()
