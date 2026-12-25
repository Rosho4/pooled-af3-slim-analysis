#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import pandas as pd


def extract_segments(json_dir: Path) -> pd.DataFrame:
    rows = []
    json_files = sorted(json_dir.glob("*.json"))

    print(f"Found {len(json_files)} JSON files in {json_dir}")

    for json_path in json_files:
        with json_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        model_name = data.get("model_name", json_path.stem)

        for analysis in data.get("sh3_domain_analyses", []):
            sh3_protein_id = analysis.get("sh3_protein_id", "Unknown")
            partner_protein_id = analysis.get("partner_protein_id", "Unknown")
            sh3_index = analysis.get("sh3_index", None)
            sh3_label = analysis.get("sh3_label", None)

            segments = analysis.get("candidate_segments", [])

            for seg in segments:
                rows.append({
                    "source_json": json_path.name,
                    "model_name": model_name,
                    "sh3_protein_id": sh3_protein_id,
                    "partner_protein_id": partner_protein_id,
                    "sh3_index": sh3_index,
                    "sh3_label": sh3_label,
                    "num_candidate_segments_for_pair": len(segments),
                    "anchor_residue": seg.get("anchor_residue"),
                    "window_start": seg.get("window_start"),
                    "window_end": seg.get("window_end"),
                    "window_sequence": seg.get("window_sequence"),
                    "mean_plddt": seg.get("mean_contacted_residue_plddt"),
                    "mean_window_plddt": seg.get("mean_window_plddt"),
                    "quality_label": seg.get("quality_label"),
                    "contact_support_label": seg.get("contact_support_label"),
                    "contact_density_in_window": seg.get("contact_density_in_window"),
                    "n_contacted_residues_in_window": seg.get("n_contacted_residues_in_window"),
                    "n_pocket_fingerprint_sh3_residues": seg.get("n_pocket_fingerprint_sh3_residues"),
                    "contacted_residues_in_window": seg.get("contacted_residues_in_window"),
                    "pocket_fingerprint_sh3_residues": seg.get("pocket_fingerprint_sh3_residues"),
                })

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract candidate SH3-binding segments from v4 JSON outputs."
    )
    parser.add_argument("--json-dir", required=True, help="Directory containing v4 JSON files.")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    args = parser.parse_args()

    json_dir = Path(args.json_dir)
    output = Path(args.output)

    if not json_dir.exists():
        raise FileNotFoundError(f"JSON directory not found: {json_dir}")

    output.parent.mkdir(parents=True, exist_ok=True)

    df = extract_segments(json_dir)
    df.to_csv(output, index=False)

    print(f"Saved {len(df)} candidate segments to {output}")


if __name__ == "__main__":
    main()