from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from .structure import safe_seq1

def median_contact_anchor(contacted_positions: List[int]) -> int:
    if not contacted_positions:
        raise ValueError("Cannot define median anchor without contacted positions")
    ordered = sorted(contacted_positions)
    return ordered[(len(ordered) - 1) // 2]


def build_fixed_window(
    anchor: int,
    available_positions: List[int],
    residue_map: Dict[int, Any],
    window_size: int,
) -> Tuple[int, int, List[Optional[int]], str]:
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    if not available_positions:
        raise ValueError("Cannot build window without available partner positions")

    min_pos = min(available_positions)
    max_pos = max(available_positions)
    half = window_size // 2

    start = anchor - half
    end = start + window_size - 1

    if start < min_pos:
        shift = min_pos - start
        start += shift
        end += shift
    if end > max_pos:
        shift = end - max_pos
        start -= shift
        end -= shift

    positions: List[Optional[int]] = list(range(start, end + 1))
    normalized_positions: List[Optional[int]] = []
    seq_chars: List[str] = []

    for pos in positions:
        residue = residue_map.get(pos)
        if residue is None:
            normalized_positions.append(None)
            seq_chars.append("X")
        else:
            normalized_positions.append(pos)
            seq_chars.append(safe_seq1(residue.resname))

    if len(normalized_positions) < window_size:
        deficit = window_size - len(normalized_positions)
        normalized_positions.extend([None] * deficit)
        seq_chars.extend(["X"] * deficit)

    if len(normalized_positions) > window_size:
        normalized_positions = normalized_positions[:window_size]
        seq_chars = seq_chars[:window_size]

    return start, end, normalized_positions, "".join(seq_chars)


def classify_contact_support(
    n_contacted_residues_in_window: int,
    n_pocket_fingerprint_domain_residues: int,
    min_partner_contacts: int,
    min_domain_contacts: int,
) -> str:
    if (
        n_contacted_residues_in_window >= min_partner_contacts
        and n_pocket_fingerprint_domain_residues >= min_domain_contacts
    ):
        return "well_supported"
    return "sparse_contacts"


def classify_quality(
    mean_contacted_residue_plddt: Optional[float],
    contact_support_label: str,
    contact_density_in_window: Optional[float],
    structural_context_label: str,
) -> str:
    if mean_contacted_residue_plddt is None:
        base = "Rejected"
    elif mean_contacted_residue_plddt > 70:
        base = "High Confidence"
    elif mean_contacted_residue_plddt > 45:
        base = "Flexible"
    else:
        base = "Rejected"

    density_tag = "unknown_density"
    if contact_density_in_window is not None:
        if contact_density_in_window >= 0.5:
            density_tag = "dense_contacts"
        elif contact_density_in_window >= 0.25:
            density_tag = "moderate_contacts"
        else:
            density_tag = "sparse_density"

    return f"{base} | {contact_support_label} | {density_tag} | {structural_context_label}"


