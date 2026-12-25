from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List

@dataclass(frozen=True)
class ResidueRef:
    chain_id: str
    resseq: int
    icode: str
    resname: str


@dataclass
class DomainAnnotation:
    protein_id: str
    domain_index: int
    domain_label: str
    domain_start: int
    domain_end: int
    source_entry: Optional[str] = None


@dataclass
class CandidateSegment:
    contact_segment_start: int
    contact_segment_end: int
    anchor_residue: int
    anchor_min_distance_angstrom: float
    window_size: int
    window_start: int
    window_end: int
    window_positions: List[Optional[int]]
    window_sequence: str
    window_secondary_structure: List[str]
    n_structured_residues_in_window: int
    fraction_structured_residues_in_window: Optional[float]
    is_structured: bool
    structural_context_label: str
    contacted_residues_in_segment: List[int]
    contacted_residues_in_window: List[int]
    n_contacted_residues_in_segment: int
    n_contacted_residues_in_window: int
    mean_window_plddt: Optional[float]
    mean_contacted_residue_plddt: Optional[float]
    mean_contacted_window_residue_plddt: Optional[float]
    contact_density_in_window: Optional[float]
    pocket_fingerprint_domain_residues: List[int]
    n_pocket_fingerprint_domain_residues: int
    contact_support_label: str
    quality_label: str


@dataclass
class DomainAnalysis:
    domain_protein_id: str
    partner_protein_id: str
    domain_chain_id: str
    partner_chain_id: str
    domain_index: int
    domain_label: str
    domain_start: int
    domain_end: int
    n_domain_partner_contacts: int
    domain_contact_residues: List[int]
    partner_contact_residues: List[int]
    mean_domain_contact_plddt: Optional[float]
    candidate_segments: List[CandidateSegment]


