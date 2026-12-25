from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import json

def save_json(result: Dict[str, Any], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)


def format_fasta_header(analysis: Dict[str, Any], seg: Dict[str, Any]) -> str:
    plddt_val = seg.get("mean_contacted_residue_plddt")
    plddt_str = "NA" if plddt_val is None else f"{plddt_val:.2f}"
    structural_label = seg.get("structural_context_label", "NA").replace("/", "-").replace(" ", "_")
    return (
        f">{analysis['domain_protein_id']}_Domain{analysis['domain_index']}_"
        f"{analysis['partner_protein_id']}_medianAnchor{seg['anchor_residue']}_"
        f"win{seg['window_start']}-{seg['window_end']}_{plddt_str}_"
        f"pc{seg['n_contacted_residues_in_window']}_sc{seg['n_pocket_fingerprint_domain_residues']}_"
        f"ss{seg.get('n_structured_residues_in_window', 'NA')}_{structural_label}"
    )


def save_fasta(result: Dict[str, Any], output_path: Path) -> bool:
    lines = []
    for analysis in result.get("domain_analyses", []):
        for seg in analysis.get("candidate_segments", []):
            lines.append(format_fasta_header(analysis, seg))
            lines.append(seg["window_sequence"])

    if not lines:
        return False  

    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    return True


def print_human_readable_summary(result: Dict[str, Any]) -> None:
    print(f"\nModel: {result['model_name']}")
    print(f"Input: {result['input_file']}")
    print(f"Distance cutoff: {result['distance_cutoff_angstrom']} Å")
    print(f"Contact gap: {result['contact_gap_residues']} residues")
    print(f"Window size: {result['window_size']}")
    print(f"pLDDT cutoff: {result['plddt_cutoff']}")
    print(f"Minimum partner contacts in window: {result['min_partner_contacts']}")
    print(f"Minimum Domain fingerprint residues: {result['min_domain_contacts']}")
    print(f"Max structured secondary-structure residues per window: {result['max_structured_residues_in_window']}")
    print(f"Structured secondary-structure codes: {result['structured_secondary_structure_codes']}")
    print(f"Allow missing secondary structure: {result['allow_missing_secondary_structure']}")
    print(f"Drop sparse segments: {result['drop_sparse']}")
    print(f"Protein-chain mapping: {result['protein_chain_mapping']}")

    analyses = result.get("domain_analyses", [])
    if not analyses:
        print("\nNo Domain domain analyses produced.")
        return

    for analysis in analyses:
        print("\n" + "=" * 72)
        print(
            f"Domain protein {analysis['domain_protein_id']} (chain {analysis['domain_chain_id']}) | "
            f"{analysis['domain_label']} {analysis['domain_start']}-{analysis['domain_end']}"
        )
        print(
            f"Partner protein {analysis['partner_protein_id']} (chain {analysis['partner_chain_id']})"
        )
        print(f"Total Domain-partner residue contacts: {analysis['n_domain_partner_contacts']}")
        print(f"Partner residues contacting Domain: {analysis['partner_contact_residues']}")
        print(f"Mean Domain contact pLDDT: {analysis['mean_domain_contact_plddt']}")

        segments = analysis.get("candidate_segments", [])
        if not segments:
            print("  No candidate segments passed the current filters.")
            continue

        print("  Candidate fixed windows:")
        for seg in segments:
            print(
                f"    - Anchor {seg['anchor_residue']} | contact segment "
                f"{seg['contact_segment_start']}-{seg['contact_segment_end']} | "
                f"window {seg['window_start']}-{seg['window_end']} | {seg['quality_label']}"
            )
            print(f"      Sequence: {seg['window_sequence']}")
            print(f"      Contacted residues in segment: {seg['contacted_residues_in_segment']}")
            print(f"      Contacted residues in window: {seg['contacted_residues_in_window']}")
            print(f"      Mean contacted residue pLDDT: {seg['mean_contacted_residue_plddt']}")
            print(f"      Contact density in window: {seg['contact_density_in_window']}")
            print(f"      Contact support: {seg['contact_support_label']}")
            print(f"      Secondary structure: {''.join(seg['window_secondary_structure'])} ({seg['structural_context_label']}; structured={seg['n_structured_residues_in_window']})")
            print(f"      Pocket fingerprint (Domain residues): {seg['pocket_fingerprint_domain_residues']}")


