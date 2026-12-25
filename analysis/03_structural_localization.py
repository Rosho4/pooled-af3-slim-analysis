#!/usr/bin/env python3
"""SH3 thesis structural localization for one extracted AF3 protein pair.

Crop the predicted domain and the particular peptide window, align ONLY the
predicted domain onto the experimental domain using US-align, apply the same
rigid transform to the peptide, then compare peptide C-alpha centroids.

Reference can be supplied as the original RCSB 1SSH.pdb (chains A/B) or as
exact split reference files from the thesis (chain S domain, chain P peptide).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from af3_slim.alignment import (
    crop_chain_to_pdb, parse_usalign_matrix, run_usalign,
    transform_pdb_coordinates,
)
from af3_slim.config import load_config
from af3_slim.annotations import load_domain_annotations
from af3_slim.localization import peptide_localization
from af3_slim.structure import load_structure, get_protein_chains, map_pair_ids_to_chains


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", type=Path, required=True, help="Pre-extracted AF3 pair PDB")
    parser.add_argument("--config", type=Path, required=True, help="Domain configuration YAML")
    parser.add_argument("--segments", type=Path, required=True, help="Consolidated extracted candidate segments CSV")
    parser.add_argument("--anchor", type=int, help="Select anchor for a model with several candidate segments")
    parser.add_argument("--reference-pdb", type=Path, help="Original experimental complex (e.g. RCSB 1SSH PDB)")
    parser.add_argument("--reference-domain-chain", default="A", help="Chain of domain in --reference-pdb")
    parser.add_argument("--reference-peptide-chain", default="B", help="Chain of peptide in --reference-pdb")
    parser.add_argument("--reference-domain-pdb", type=Path, help="Thesis split reference domain PDB, chain S")
    parser.add_argument("--reference-peptide-pdb", type=Path, help="Thesis split reference peptide PDB, chain P")
    align_group = parser.add_mutually_exclusive_group(required=True)
    align_group.add_argument("--usalign", type=str, help="US-align executable (same tool as thesis)")
    align_group.add_argument("--matrix-file", type=Path, help="Existing US-align matrix computed for this exact domain/reference")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if (args.reference_pdb is None) == (args.reference_domain_pdb is None):
        parser.error("Supply either --reference-pdb OR --reference-domain-pdb with --reference-peptide-pdb")
    if args.reference_domain_pdb is not None and args.reference_peptide_pdb is None:
        parser.error("--reference-peptide-pdb is required with --reference-domain-pdb")

    config = load_config(args.config)
    annotations = load_domain_annotations(config["annotations"])
    model = load_structure(args.pdb)
    chains = get_protein_chains(model)
    ids_to_chains = map_pair_ids_to_chains(args.pdb, list(chains))
    model_name = args.pdb.stem.lower()
    table = pd.read_csv(args.segments)
    # Accept both the archived thesis table (sh3_*) and the reusable pipeline's
    # own consolidated output (domain_*). This keeps extraction, consolidation and localization interoperable.
    domain_protein_col = "domain_protein_id" if "domain_protein_id" in table else "sh3_protein_id"
    domain_index_col = "domain_index" if "domain_index" in table else "sh3_index"
    required = {"model_name", domain_protein_col, "partner_protein_id", domain_index_col,
                "window_start", "window_end", "anchor_residue"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Segment table is missing fields: {sorted(missing)}")
    matches = table.loc[table["model_name"].astype(str).str.lower().eq(model_name)].copy()
    if args.anchor is not None:
        matches = matches[matches["anchor_residue"].eq(args.anchor)]
    if len(matches) != 1:
        raise ValueError(f"Need exactly one matching segment for {model_name}, found {len(matches)}; use --anchor")
    row = matches.iloc[0]
    domain_protein = str(row[domain_protein_col]).lower()
    partner_protein = str(row["partner_protein_id"]).lower()
    domain_idx = int(row[domain_index_col])
    if domain_protein not in ids_to_chains or partner_protein not in ids_to_chains:
        raise ValueError("Table protein identities do not match the input PDB filename")
    matches_ann = [x for x in annotations[domain_protein] if x.domain_index == domain_idx]
    if len(matches_ann) != 1:
        raise ValueError(f"Expected one annotation for {domain_protein} domain {domain_idx}")
    annotation = matches_ann[0]

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    domain_path = output_dir / "predicted_domain.pdb"
    peptide_path = output_dir / "predicted_peptide.pdb"
    crop_chain_to_pdb(args.pdb, ids_to_chains[domain_protein], domain_path,
                      new_chain_id="S", start=annotation.domain_start, end=annotation.domain_end)
    crop_chain_to_pdb(args.pdb, ids_to_chains[partner_protein], peptide_path,
                      new_chain_id="P", start=int(row["window_start"]), end=int(row["window_end"]))

    if args.reference_pdb is not None:
        reference_domain = output_dir / "reference_domain.pdb"
        reference_peptide = output_dir / "reference_peptide.pdb"
        crop_chain_to_pdb(args.reference_pdb, args.reference_domain_chain, reference_domain, new_chain_id="S")
        crop_chain_to_pdb(args.reference_pdb, args.reference_peptide_chain, reference_peptide, new_chain_id="P")
    else:
        reference_domain = args.reference_domain_pdb
        reference_peptide = args.reference_peptide_pdb

    matrix = output_dir / "usalign_matrix.txt"
    if args.matrix_file is not None:
        if args.matrix_file.resolve() != matrix.resolve():
            shutil.copyfile(args.matrix_file, matrix)
        transform = parse_usalign_matrix(matrix)
    else:
        transform = run_usalign(domain_path, reference_domain, args.usalign, matrix,
                                output_dir / "usalign.log")

    transformed_domain = output_dir / "aligned_domain.pdb"
    transformed_peptide = output_dir / "transformed_peptide.pdb"
    transform_pdb_coordinates(domain_path, transformed_domain, transform, chain_id="S")
    transform_pdb_coordinates(peptide_path, transformed_peptide, transform, chain_id="P")
    result = peptide_localization(transformed_peptide, reference_peptide)
    result.update({
        "model_name": model_name,
        "domain_protein_id": domain_protein,
        "partner_protein_id": partner_protein,
        "domain_index": domain_idx,
        "window_start": int(row["window_start"]),
        "window_end": int(row["window_end"]),
        "anchor_residue": int(row["anchor_residue"]),
        "window_sequence": str(row.get("window_sequence", "")),
        "transformed_peptide_pdb": str(transformed_peptide),
        "reference_peptide_pdb": str(reference_peptide),
        "matrix_file": str(matrix),
    })
    (output_dir / "localization.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # Optional ChimeraX visualization: reference domain/peptide vs transformed pair.
    # All structures occupy the same frame because ONLY the domain was fitted.
    def quoted_path(path: Path) -> str:
        return '"' + str(Path(path).resolve()).replace('\"', '') + '"'

    chimera = output_dir / "view_localization.cxc"
    chimera.write_text(
        f"open {quoted_path(reference_domain)}\n"
        f"open {quoted_path(reference_peptide)}\n"
        f"open {quoted_path(transformed_domain)}\n"
        f"open {quoted_path(transformed_peptide)}\n"
        "cartoon #1,3\n"
        "style #2,4 stick\n"
        "color #1 royalblue\n"
        "color #2 red\n"
        "color #3 lightgray\n"
        "color #4 gold\n"
        "transparency #3 70\n"
        "view\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
