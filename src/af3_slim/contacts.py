from __future__ import annotations

from typing import Any, List, Tuple
from .models import ResidueRef
from .structure import min_heavy_atom_distance, residue_to_ref

def contiguous_segments(positions: List[int], max_gap: int = 2) -> List[Tuple[int, int]]:
    if not positions:
        return []

    positions = sorted(set(positions))
    segments: List[Tuple[int, int]] = []
    start = positions[0]
    prev = positions[0]

    for pos in positions[1:]:
        if pos - prev <= max_gap:
            prev = pos
        else:
            segments.append((start, prev))
            start = pos
            prev = pos

    segments.append((start, prev))
    return segments


def find_domain_to_chain_contacts(
    domain_chain_id: str,
    domain_residues: List[Any],
    partner_chain_id: str,
    partner_residues: List[Any],
    distance_cutoff: float = 5.0,
) -> List[Tuple[ResidueRef, ResidueRef, float]]:
    contacts = []
    for res_a in domain_residues:
        for res_b in partner_residues:
            d = min_heavy_atom_distance(res_a, res_b)
            if d <= distance_cutoff:
                contacts.append((residue_to_ref(domain_chain_id, res_a), residue_to_ref(partner_chain_id, res_b), d))
    return contacts


