from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from Bio.PDB import PDBParser, is_aa
from Bio.SeqUtils import seq1
from .models import ResidueRef

AA3_TO_1_FALLBACK = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O",
}


def safe_seq1(resname: str) -> str:
    resname = resname.upper()
    if resname in AA3_TO_1_FALLBACK:
        return AA3_TO_1_FALLBACK[resname]
    try:
        return seq1(resname)
    except Exception:
        return "X"


def load_structure(pdb_path: Path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))
    return structure[0]


def get_protein_chains(model) -> Dict[str, List[Any]]:
    chains: Dict[str, List[Any]] = {}
    for chain in model:
        residues: List[Any] = []
        for residue in chain:
            if not is_aa(residue, standard=True):
                continue
            hetflag, _, _ = residue.id
            if hetflag.strip():
                continue
            residues.append(residue)
        if residues:
            chains[chain.id] = residues
    return chains


def residue_to_ref(chain_id: str, residue) -> ResidueRef:
    _, resseq, icode = residue.id
    return ResidueRef(
        chain_id=chain_id,
        resseq=int(resseq),
        icode=str(icode).strip(),
        resname=residue.resname,
    )


def heavy_atom_coords(residue) -> np.ndarray:
    coords = []
    for atom in residue:
        element = getattr(atom, "element", "").strip()
        if element == "H":
            continue
        coords.append(atom.coord)
    if not coords:
        return np.empty((0, 3), dtype=float)
    return np.asarray(coords, dtype=float)


def min_heavy_atom_distance(res1, res2) -> float:
    xyz1 = heavy_atom_coords(res1)
    xyz2 = heavy_atom_coords(res2)
    if xyz1.size == 0 or xyz2.size == 0:
        return float("inf")

    diff = xyz1[:, None, :] - xyz2[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    return float(np.sqrt(np.min(dist2)))


def residue_plddt(residue) -> Optional[float]:
    vals = []
    for atom in residue:
        try:
            vals.append(float(atom.bfactor))
        except Exception:
            continue
    if not vals:
        return None
    return float(np.mean(vals))


def mean_or_none(values: List[Optional[float]]) -> Optional[float]:
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return float(np.mean(valid))


def parse_pair_ids_from_filename(pdb_path: Path) -> Tuple[str, str]:
    parts = pdb_path.stem.split("_")
    if len(parts) != 2:
        raise ValueError(f"Expected filename like 'protein1_protein2.pdb', got: {pdb_path.name}")
    return parts[0].lower(), parts[1].lower()


def map_pair_ids_to_chains(pdb_path: Path, chain_ids: List[str]) -> Dict[str, str]:
    if len(chain_ids) != 2:
        raise ValueError(f"Expected exactly 2 protein chains, found {len(chain_ids)}: {chain_ids}")

    protein1, protein2 = parse_pair_ids_from_filename(pdb_path)
    return {protein1: chain_ids[0], protein2: chain_ids[1]}


def select_residue_range(residues: List[Any], start: int, end: int) -> List[Any]:
    out = []
    for res in residues:
        _, resseq, _ = res.id
        if start <= int(resseq) <= end:
            out.append(res)
    return out


def residue_number_to_residue_map(residues: List[Any]) -> Dict[int, Any]:
    out: Dict[int, Any] = {}
    for res in residues:
        _, resseq, _ = res.id
        out[int(resseq)] = res
    return out


def positions_plddt_summary(residue_map: Dict[int, Any], positions: List[Optional[int]]) -> Optional[float]:
    vals: List[Optional[float]] = []
    for pos in positions:
        if pos is None:
            continue
        residue = residue_map.get(pos)
        if residue is not None:
            vals.append(residue_plddt(residue))
    return mean_or_none(vals)


