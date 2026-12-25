from __future__ import annotations

from pathlib import Path
from collections import defaultdict
from dataclasses import asdict
from typing import Any, Dict, List, Optional
from .models import DomainAnnotation, DomainAnalysis, CandidateSegment
from .structure import load_structure, get_protein_chains, map_pair_ids_to_chains, select_residue_range, residue_number_to_residue_map, positions_plddt_summary
from .annotations import load_domain_annotations
from .secondary_structure import load_secondary_structure_by_chain, window_secondary_structure_summary, STRUCTURED_SS_CODES
from .contacts import contiguous_segments, find_domain_to_chain_contacts
from .segments import median_contact_anchor, build_fixed_window, classify_contact_support, classify_quality

def analyze_single_domain(
    pdb_path: Path,
    chains: Dict[str, List[Any]],
    domain_protein_id: str,
    partner_protein_id: str,
    domain_chain_id: str,
    partner_chain_id: str,
    domain_annotation: DomainAnnotation,
    distance_cutoff: float,
    contact_gap: int,
    window_size: int,
    plddt_cutoff: float,
    min_partner_contacts: int,
    min_domain_contacts: int,
    drop_sparse: bool,
    partner_secondary_structure: Dict[int, str],
    max_structured_residues: int,
) -> DomainAnalysis:
    domain_chain_residues = chains[domain_chain_id]
    partner_chain_residues = chains[partner_chain_id]

    domain_residues = select_residue_range(
        domain_chain_residues,
        domain_annotation.domain_start,
        domain_annotation.domain_end,
    )
    if not domain_residues:
        raise ValueError(
            f"No residues found in Domain range {domain_annotation.domain_start}-{domain_annotation.domain_end} "
            f"for protein {domain_protein_id} chain {domain_chain_id}."
        )

    contacts = find_domain_to_chain_contacts(
        domain_chain_id=domain_chain_id,
        domain_residues=domain_residues,
        partner_chain_id=partner_chain_id,
        partner_residues=partner_chain_residues,
        distance_cutoff=distance_cutoff,
    )

    domain_contact_residues = sorted({c[0].resseq for c in contacts})
    partner_contact_residues = sorted({c[1].resseq for c in contacts})

    domain_residue_map = residue_number_to_residue_map(domain_chain_residues)
    partner_residue_map = residue_number_to_residue_map(partner_chain_residues)
    partner_available_positions = sorted(partner_residue_map.keys())

    mean_domain_contact_plddt = positions_plddt_summary(domain_residue_map, domain_contact_residues)

    partner_to_contact_distances: Dict[int, List[float]] = defaultdict(list)
    partner_to_domain_contacts: Dict[int, set[int]] = defaultdict(set)
    for domain_ref, partner_ref, dist in contacts:
        partner_to_contact_distances[partner_ref.resseq].append(dist)
        partner_to_domain_contacts[partner_ref.resseq].add(domain_ref.resseq)

    candidate_segments: List[CandidateSegment] = []
    raw_segments = contiguous_segments(partner_contact_residues, max_gap=contact_gap)

    for seg_start, seg_end in raw_segments:
        contacted_in_segment = [p for p in partner_contact_residues if seg_start <= p <= seg_end]
        if not contacted_in_segment:
            continue

        # v5 anchor: center on the median residue number among all partner
        # residues in this contact segment that satisfy the distance cutoff,
        # rather than on the single closest residue.
        anchor = median_contact_anchor(contacted_in_segment)
        anchor_min_distance = min(partner_to_contact_distances.get(anchor, [float("inf")]))

        window_start, window_end, window_positions, window_sequence = build_fixed_window(
            anchor=anchor,
            available_positions=partner_available_positions,
            residue_map=partner_residue_map,
            window_size=window_size,
        )

        (
            window_secondary_structure,
            n_structured_residues,
            fraction_structured_residues,
            is_structured,
            structural_context_label,
        ) = window_secondary_structure_summary(
            partner_secondary_structure,
            window_positions,
            max_structured_residues=max_structured_residues,
        )

        # Secondary-structure filter: reject windows with >3 residues in H/E states.
        if is_structured:
            continue

        contacted_in_window = [
            p for p in contacted_in_segment
            if any((wp is not None and wp == p) for wp in window_positions)
        ]

        mean_window_plddt = positions_plddt_summary(partner_residue_map, window_positions)
        mean_contacted_segment_plddt = positions_plddt_summary(
            partner_residue_map,
            [p for p in contacted_in_segment]
        )
        mean_contacted_window_plddt = positions_plddt_summary(
            partner_residue_map,
            [p for p in contacted_in_window]
        )

        n_real_window_positions = sum(1 for p in window_positions if p is not None)
        contact_density_in_window: Optional[float] = None
        if n_real_window_positions > 0:
            contact_density_in_window = len(contacted_in_window) / n_real_window_positions

        pocket_fingerprint = sorted(
            {
                domain_pos
                for partner_pos in contacted_in_window
                for domain_pos in partner_to_domain_contacts.get(partner_pos, set())
            }
        )

        n_contacted_in_window = len(contacted_in_window)
        n_pocket_fingerprint = len(pocket_fingerprint)

        contact_support_label = classify_contact_support(
            n_contacted_residues_in_window=n_contacted_in_window,
            n_pocket_fingerprint_domain_residues=n_pocket_fingerprint,
            min_partner_contacts=min_partner_contacts,
            min_domain_contacts=min_domain_contacts,
        )

        quality_label = classify_quality(
            mean_contacted_residue_plddt=mean_contacted_segment_plddt,
            contact_support_label=contact_support_label,
            contact_density_in_window=contact_density_in_window,
            structural_context_label=structural_context_label,
        )

        if mean_contacted_segment_plddt is None or mean_contacted_segment_plddt <= plddt_cutoff:
            continue

        if drop_sparse and contact_support_label == "sparse_contacts":
            continue

        candidate_segments.append(
            CandidateSegment(
                contact_segment_start=seg_start,
                contact_segment_end=seg_end,
                anchor_residue=anchor,
                anchor_min_distance_angstrom=anchor_min_distance,
                window_size=window_size,
                window_start=window_start,
                window_end=window_end,
                window_positions=window_positions,
                window_sequence=window_sequence,
                window_secondary_structure=window_secondary_structure,
                n_structured_residues_in_window=n_structured_residues,
                fraction_structured_residues_in_window=fraction_structured_residues,
                is_structured=is_structured,
                structural_context_label=structural_context_label,
                contacted_residues_in_segment=contacted_in_segment,
                contacted_residues_in_window=contacted_in_window,
                n_contacted_residues_in_segment=len(contacted_in_segment),
                n_contacted_residues_in_window=n_contacted_in_window,
                mean_window_plddt=mean_window_plddt,
                mean_contacted_residue_plddt=mean_contacted_segment_plddt,
                mean_contacted_window_residue_plddt=mean_contacted_window_plddt,
                contact_density_in_window=contact_density_in_window,
                pocket_fingerprint_domain_residues=pocket_fingerprint,
                n_pocket_fingerprint_domain_residues=n_pocket_fingerprint,
                contact_support_label=contact_support_label,
                quality_label=quality_label,
            )
        )

    return DomainAnalysis(
        domain_protein_id=domain_protein_id,
        partner_protein_id=partner_protein_id,
        domain_chain_id=domain_chain_id,
        partner_chain_id=partner_chain_id,
        domain_index=domain_annotation.domain_index,
        domain_label=domain_annotation.domain_label,
        domain_start=domain_annotation.domain_start,
        domain_end=domain_annotation.domain_end,
        n_domain_partner_contacts=len(contacts),
        domain_contact_residues=domain_contact_residues,
        partner_contact_residues=partner_contact_residues,
        mean_domain_contact_plddt=mean_domain_contact_plddt,
        candidate_segments=candidate_segments,
    )


def analyze_pdb_v5(
    pdb_path: Path,
    annotation_tsv: Path,
    distance_cutoff: float = 5.0,
    contact_gap: int = 2,
    window_size: int = 11,
    plddt_cutoff: float = 45.0,
    min_partner_contacts: int = 2,
    min_domain_contacts: int = 3,
    max_structured_residues: int = 3,
    secondary_structure_table: Optional[Path] = None,
    allow_missing_secondary_structure: bool = False,
    drop_sparse: bool = False,
    domain_protein_override: Optional[str] = None,
    domain_index_override: Optional[int] = None,
) -> Dict[str, Any]:
    model = load_structure(pdb_path)
    chains = get_protein_chains(model)

    if len(chains) != 2:
        raise ValueError(f"{pdb_path.name}: expected exactly 2 protein chains, found {len(chains)}")

    secondary_structure_by_chain = load_secondary_structure_by_chain(
        secondary_structure_table=secondary_structure_table,
        model_name=pdb_path.stem,
        chain_ids=list(chains.keys()),
        allow_missing_secondary_structure=allow_missing_secondary_structure,
    )

    chain_ids = list(chains.keys())
    id_to_chain = map_pair_ids_to_chains(pdb_path, chain_ids)
    pair_ids = list(id_to_chain.keys())
    annotations = load_domain_annotations(annotation_tsv)

    candidate_domain_proteins = [protein_id for protein_id in pair_ids if protein_id in annotations]

    if domain_protein_override:
        domain_protein_override = domain_protein_override.lower()
        if domain_protein_override not in pair_ids:
            raise ValueError(
                f"--domain-protein {domain_protein_override} is not one of the proteins in filename: {pair_ids}"
            )
        if domain_protein_override not in annotations:
            raise ValueError(
                f"--domain-protein {domain_protein_override} has no Domain annotation in {annotation_tsv}"
            )
        candidate_domain_proteins = [domain_protein_override]

    if not candidate_domain_proteins:
        raise ValueError(f"Neither protein in {pdb_path.name} has Domain annotation in {annotation_tsv}")

    analyses: List[DomainAnalysis] = []

    for domain_protein_id in candidate_domain_proteins:
        partner_protein_id = pair_ids[0] if pair_ids[1] == domain_protein_id else pair_ids[1]
        domain_chain_id = id_to_chain[domain_protein_id]
        partner_chain_id = id_to_chain[partner_protein_id]

        domain_annotations = annotations[domain_protein_id]
        if domain_index_override is not None:
            domain_annotations = [x for x in domain_annotations if x.domain_index == domain_index_override]
            if not domain_annotations:
                raise ValueError(
                    f"Protein {domain_protein_id} has no Domain domain with index {domain_index_override}"
                )

        for domain_ann in domain_annotations:
            analyses.append(
                analyze_single_domain(
                    pdb_path=pdb_path,
                    chains=chains,
                    domain_protein_id=domain_protein_id,
                    partner_protein_id=partner_protein_id,
                    domain_chain_id=domain_chain_id,
                    partner_chain_id=partner_chain_id,
                    domain_annotation=domain_ann,
                    distance_cutoff=distance_cutoff,
                    contact_gap=contact_gap,
                    window_size=window_size,
                    plddt_cutoff=plddt_cutoff,
                    min_partner_contacts=min_partner_contacts,
                    min_domain_contacts=min_domain_contacts,
                    drop_sparse=drop_sparse,
                    partner_secondary_structure=secondary_structure_by_chain.get(partner_chain_id, {}),
                    max_structured_residues=max_structured_residues,
                )
            )

    return {
        "model_name": pdb_path.stem,
        "input_file": str(pdb_path),
        "distance_cutoff_angstrom": distance_cutoff,
        "contact_gap_residues": contact_gap,
        "window_size": window_size,
        "plddt_cutoff": plddt_cutoff,
        "min_partner_contacts": min_partner_contacts,
        "min_domain_contacts": min_domain_contacts,
        "max_structured_residues_in_window": max_structured_residues,
        "structured_secondary_structure_codes": sorted(STRUCTURED_SS_CODES),
        "secondary_structure_table": str(secondary_structure_table) if secondary_structure_table else None,
        "allow_missing_secondary_structure": allow_missing_secondary_structure,
        "drop_sparse": drop_sparse,
        "protein_chain_mapping": id_to_chain,
        "domain_analyses": [asdict(analysis) for analysis in analyses],
    }


