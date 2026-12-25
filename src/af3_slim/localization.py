"""Peptide C-alpha geometric-centroid localization from the MSc thesis.

The original notebooks called this distance 'COM', but it is NOT mass-weighted:
    centroid = mean([CA_x, CA_y, CA_z] for each observed peptide residue)
    d = ||centroid_transformed_prediction - centroid_experimental_reference||_2
The domain is aligned first; peptides are NOT independently superposed.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from .alignment import ca_coordinates


def ca_centroid(ca_xyz: np.ndarray) -> np.ndarray:
    coords = np.asarray(ca_xyz, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) == 0:
        raise ValueError("Require a non-empty N x 3 array of C-alpha coordinates")
    if not np.isfinite(coords).all():
        raise ValueError("C-alpha coordinates must be finite")
    return coords.mean(axis=0)


def peptide_localization(
    transformed_peptide: Path,
    reference_peptide: Path,
    *,
    transformed_chain: str = "P",
    reference_chain: str = "P",
    threshold_angstrom: float = 8.0,
) -> dict:
    """Return a geometry-only localization record, with no binding-pose inference."""
    mobile = ca_coordinates(transformed_peptide, chain_id=transformed_chain)
    ref = ca_coordinates(reference_peptide, chain_id=reference_chain)
    mc, rc = ca_centroid(mobile), ca_centroid(ref)
    distance = float(np.linalg.norm(mc - rc))
    return {
        "n_predicted_ca": int(len(mobile)),
        "n_reference_ca": int(len(ref)),
        "predicted_ca_centroid_xyz": mc.tolist(),
        "reference_ca_centroid_xyz": rc.tolist(),
        "distance_to_reference_angstrom": distance,
        "within_threshold": bool(distance <= threshold_angstrom),
        "threshold_angstrom": float(threshold_angstrom),
        "centroid_definition": "arithmetic mean of peptide C-alpha atom coordinates (not mass weighted)",
    }
