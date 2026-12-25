from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from Bio.PDB import PDBParser, is_aa  # type: ignore
from Bio.SeqUtils import seq1  # type: ignore


# =========================
# Data classes
# =========================


@dataclass(frozen=True)
class ResidueRef:
    chain_id: str
    resseq: int
    icode: str
    resname: str


@dataclass
class SH3DomainAnnotation:
    protein_id: str
    sh3_index: int
    sh3_label: str
    sh3_start: int
    sh3_end: int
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
    pocket_fingerprint_sh3_residues: List[int]
    n_pocket_fingerprint_sh3_residues: int
    contact_support_label: str
    quality_label: str


@dataclass
class SH3DomainAnalysis:
    sh3_protein_id: str
    partner_protein_id: str
    sh3_chain_id: str
    partner_chain_id: str
    sh3_index: int
    sh3_label: str
    sh3_start: int
    sh3_end: int
    n_sh3_partner_contacts: int
    sh3_contact_residues: List[int]
    partner_contact_residues: List[int]
    mean_sh3_contact_plddt: Optional[float]
    candidate_segments: List[CandidateSegment]


AA3_TO_1_FALLBACK = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O",
}




# =========================
# Basic helpers
# =========================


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


# =========================
# Annotation loading
# =========================


def load_sh3_annotations(tsv_path: Path) -> Dict[str, List[SH3DomainAnnotation]]:
    annotations: Dict[str, List[SH3DomainAnnotation]] = defaultdict(list)

    with tsv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"protein_id", "sh3_index", "sh3_label", "sh3_start", "sh3_end"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Annotation file missing columns: {sorted(missing)}")

        for row in reader:
            protein_id = row["protein_id"].strip().lower()
            annotations[protein_id].append(
                SH3DomainAnnotation(
                    protein_id=protein_id,
                    sh3_index=int(row["sh3_index"]),
                    sh3_label=row["sh3_label"].strip(),
                    sh3_start=int(row["sh3_start"]),
                    sh3_end=int(row["sh3_end"]),
                    source_entry=row.get("source_entry", "").strip() or None,
                )
            )

    for protein_id in annotations:
        annotations[protein_id].sort(key=lambda x: (x.sh3_start, x.sh3_end, x.sh3_index))

    return dict(annotations)


# =========================
# Filename / chain mapping
# =========================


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


# =========================
# Residue selection and mappings
# =========================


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


STRUCTURED_SS_CODES = {"H", "E"}
SS_UNKNOWN_CODE = "?"


def _read_secondary_structure_table_for_model(
    table_path: Path,
    model_name: str,
) -> Any:
    """Load secondary-structure rows for one model from CSV/TSV/Parquet.

    Expected columns from the PyDSSP preprocessing table:
      model, chain, residue_number, residue_name, ss3, is_structured

    `table_path` can be:
      1. a directory containing per-model files named <model>.ss.csv
      2. a single .csv/.tsv file containing all models
      3. a single .parquet/.pq file containing all models
    """
    try:
        import pandas as pd  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Reading the secondary-structure table requires pandas. Install pandas "
            "or provide per-model CSV files and add pandas to the environment."
        ) from exc

    table_path = Path(table_path)

    if table_path.is_dir():
        candidates = [
            table_path / f"{model_name}.ss.csv",
            table_path / f"{model_name}.secondary_structure.csv",
            table_path / f"{model_name}.csv",
        ]
        for candidate in candidates:
            if candidate.exists():
                return pd.read_csv(candidate)
        raise FileNotFoundError(
            f"Could not find a per-model secondary-structure CSV for {model_name} in {table_path}"
        )

    suffix = table_path.suffix.lower()

    if suffix in {".parquet", ".pq"}:
        # Fast path for a partition/filter-capable parquet backend.
        try:
            return pd.read_parquet(table_path, filters=[("model", "==", model_name)])
        except Exception:
            df = pd.read_parquet(table_path)
            return df[df["model"].astype(str) == model_name]

    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        chunks = []
        for chunk in pd.read_csv(table_path, sep=sep, chunksize=250_000):
            if "model" not in chunk.columns:
                raise ValueError("Secondary-structure table is missing required column: model")
            hit = chunk[chunk["model"].astype(str) == model_name]
            if not hit.empty:
                chunks.append(hit)
        if not chunks:
            return pd.DataFrame(columns=["model", "chain", "residue_number", "ss3", "is_structured"])
        return pd.concat(chunks, ignore_index=True)

    raise ValueError(
        f"Unsupported secondary-structure table format: {table_path}. "
        "Use a directory of .ss.csv files, a .csv/.tsv table, or a .parquet file."
    )


def load_secondary_structure_by_chain(
    secondary_structure_table: Optional[Path],
    model_name: str,
    chain_ids: List[str],
    allow_missing_secondary_structure: bool = False,
) -> Dict[str, Dict[int, str]]:
    """Return PyDSSP secondary structure keyed as chain -> residue_number -> ss code.

    This replaces the old inline Bio.PDB.DSSP call. It expects secondary structure
    to have been precomputed once with PyDSSP and stored externally.

    PyDSSP c3 output in your run uses:
      H = helix-like
      E = beta-strand-like
      - or C = coil / no regular secondary structure
      ? = unavailable / missing in the table
    """
    if secondary_structure_table is None:
        if allow_missing_secondary_structure:
            return {chain_id: {} for chain_id in chain_ids}
        raise ValueError(
            "No secondary-structure table was provided. Use --secondary-structure-table "
            "or rerun with --allow-missing-secondary-structure."
        )

    df = _read_secondary_structure_table_for_model(Path(secondary_structure_table), model_name)

    required = {"chain", "residue_number", "ss3"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Secondary-structure table for {model_name} is missing required columns: {sorted(missing)}"
        )

    if df.empty:
        if allow_missing_secondary_structure:
            return {chain_id: {} for chain_id in chain_ids}
        raise ValueError(
            f"No secondary-structure rows found for model {model_name} in {secondary_structure_table}"
        )

    ss_by_chain: Dict[str, Dict[int, str]] = {chain_id: {} for chain_id in chain_ids}
    for row in df.itertuples(index=False):
        chain = str(getattr(row, "chain"))
        try:
            resnum = int(getattr(row, "residue_number"))
        except Exception:
            continue
        ss_code = str(getattr(row, "ss3")).strip()
        if not ss_code or ss_code.lower() == "nan":
            ss_code = SS_UNKNOWN_CODE
        ss_by_chain.setdefault(chain, {})[resnum] = ss_code

    return ss_by_chain


def window_secondary_structure_summary(
    ss_by_residue: Dict[int, str],
    positions: List[Optional[int]],
    max_structured_residues: int = 3,
) -> Tuple[List[str], int, Optional[float], bool, str]:
    codes: List[str] = []
    for pos in positions:
        if pos is None:
            codes.append(SS_UNKNOWN_CODE)
        else:
            codes.append(ss_by_residue.get(pos, SS_UNKNOWN_CODE))

    real_codes = [code for pos, code in zip(positions, codes) if pos is not None]
    structured_count = sum(1 for code in real_codes if code in STRUCTURED_SS_CODES)
    fraction_structured: Optional[float] = None
    if real_codes:
        fraction_structured = structured_count / len(real_codes)

    is_structured = structured_count > max_structured_residues
    structural_context_label = "Rejected/Structured" if is_structured else "Flexible/Unstructured"
    return codes, structured_count, fraction_structured, is_structured, structural_context_label


def median_contact_anchor(contacted_positions: List[int]) -> int:
    if not contacted_positions:
        raise ValueError("Cannot define median anchor without contacted positions")
    ordered = sorted(contacted_positions)
    return ordered[(len(ordered) - 1) // 2]


# =========================
# Contact analysis
# =========================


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


# =========================
# Window / extraction helpers
# =========================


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



def positions_plddt_summary(residue_map: Dict[int, Any], positions: List[Optional[int]]) -> Optional[float]:
    vals: List[Optional[float]] = []
    for pos in positions:
        if pos is None:
            continue
        residue = residue_map.get(pos)
        if residue is not None:
            vals.append(residue_plddt(residue))
    return mean_or_none(vals)



def classify_contact_support(
    n_contacted_residues_in_window: int,
    n_pocket_fingerprint_sh3_residues: int,
    min_partner_contacts: int,
    min_sh3_contacts: int,
) -> str:
    if (
        n_contacted_residues_in_window >= min_partner_contacts
        and n_pocket_fingerprint_sh3_residues >= min_sh3_contacts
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


# =========================
# Core analysis
# =========================


def analyze_single_sh3_domain(
    pdb_path: Path,
    chains: Dict[str, List[Any]],
    sh3_protein_id: str,
    partner_protein_id: str,
    sh3_chain_id: str,
    partner_chain_id: str,
    sh3_annotation: SH3DomainAnnotation,
    distance_cutoff: float,
    contact_gap: int,
    window_size: int,
    plddt_cutoff: float,
    min_partner_contacts: int,
    min_sh3_contacts: int,
    drop_sparse: bool,
    partner_secondary_structure: Dict[int, str],
    max_structured_residues: int,
) -> SH3DomainAnalysis:
    sh3_chain_residues = chains[sh3_chain_id]
    partner_chain_residues = chains[partner_chain_id]

    sh3_domain_residues = select_residue_range(
        sh3_chain_residues,
        sh3_annotation.sh3_start,
        sh3_annotation.sh3_end,
    )
    if not sh3_domain_residues:
        raise ValueError(
            f"No residues found in SH3 range {sh3_annotation.sh3_start}-{sh3_annotation.sh3_end} "
            f"for protein {sh3_protein_id} chain {sh3_chain_id}."
        )

    contacts = find_domain_to_chain_contacts(
        domain_chain_id=sh3_chain_id,
        domain_residues=sh3_domain_residues,
        partner_chain_id=partner_chain_id,
        partner_residues=partner_chain_residues,
        distance_cutoff=distance_cutoff,
    )

    sh3_contact_residues = sorted({c[0].resseq for c in contacts})
    partner_contact_residues = sorted({c[1].resseq for c in contacts})

    sh3_residue_map = residue_number_to_residue_map(sh3_chain_residues)
    partner_residue_map = residue_number_to_residue_map(partner_chain_residues)
    partner_available_positions = sorted(partner_residue_map.keys())

    mean_sh3_contact_plddt = positions_plddt_summary(sh3_residue_map, sh3_contact_residues)

    partner_to_contact_distances: Dict[int, List[float]] = defaultdict(list)
    partner_to_sh3_contacts: Dict[int, set[int]] = defaultdict(set)
    for sh3_ref, partner_ref, dist in contacts:
        partner_to_contact_distances[partner_ref.resseq].append(dist)
        partner_to_sh3_contacts[partner_ref.resseq].add(sh3_ref.resseq)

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
                sh3_pos
                for partner_pos in contacted_in_window
                for sh3_pos in partner_to_sh3_contacts.get(partner_pos, set())
            }
        )

        n_contacted_in_window = len(contacted_in_window)
        n_pocket_fingerprint = len(pocket_fingerprint)

        contact_support_label = classify_contact_support(
            n_contacted_residues_in_window=n_contacted_in_window,
            n_pocket_fingerprint_sh3_residues=n_pocket_fingerprint,
            min_partner_contacts=min_partner_contacts,
            min_sh3_contacts=min_sh3_contacts,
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
                pocket_fingerprint_sh3_residues=pocket_fingerprint,
                n_pocket_fingerprint_sh3_residues=n_pocket_fingerprint,
                contact_support_label=contact_support_label,
                quality_label=quality_label,
            )
        )

    return SH3DomainAnalysis(
        sh3_protein_id=sh3_protein_id,
        partner_protein_id=partner_protein_id,
        sh3_chain_id=sh3_chain_id,
        partner_chain_id=partner_chain_id,
        sh3_index=sh3_annotation.sh3_index,
        sh3_label=sh3_annotation.sh3_label,
        sh3_start=sh3_annotation.sh3_start,
        sh3_end=sh3_annotation.sh3_end,
        n_sh3_partner_contacts=len(contacts),
        sh3_contact_residues=sh3_contact_residues,
        partner_contact_residues=partner_contact_residues,
        mean_sh3_contact_plddt=mean_sh3_contact_plddt,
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
    min_sh3_contacts: int = 3,
    max_structured_residues: int = 3,
    secondary_structure_table: Optional[Path] = None,
    allow_missing_secondary_structure: bool = False,
    drop_sparse: bool = False,
    sh3_protein_override: Optional[str] = None,
    sh3_index_override: Optional[int] = None,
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
    annotations = load_sh3_annotations(annotation_tsv)

    candidate_sh3_proteins = [protein_id for protein_id in pair_ids if protein_id in annotations]

    if sh3_protein_override:
        sh3_protein_override = sh3_protein_override.lower()
        if sh3_protein_override not in pair_ids:
            raise ValueError(
                f"--sh3-protein {sh3_protein_override} is not one of the proteins in filename: {pair_ids}"
            )
        if sh3_protein_override not in annotations:
            raise ValueError(
                f"--sh3-protein {sh3_protein_override} has no SH3 annotation in {annotation_tsv}"
            )
        candidate_sh3_proteins = [sh3_protein_override]

    if not candidate_sh3_proteins:
        raise ValueError(f"Neither protein in {pdb_path.name} has SH3 annotation in {annotation_tsv}")

    analyses: List[SH3DomainAnalysis] = []

    for sh3_protein_id in candidate_sh3_proteins:
        partner_protein_id = pair_ids[0] if pair_ids[1] == sh3_protein_id else pair_ids[1]
        sh3_chain_id = id_to_chain[sh3_protein_id]
        partner_chain_id = id_to_chain[partner_protein_id]

        domain_annotations = annotations[sh3_protein_id]
        if sh3_index_override is not None:
            domain_annotations = [x for x in domain_annotations if x.sh3_index == sh3_index_override]
            if not domain_annotations:
                raise ValueError(
                    f"Protein {sh3_protein_id} has no SH3 domain with index {sh3_index_override}"
                )

        for sh3_ann in domain_annotations:
            analyses.append(
                analyze_single_sh3_domain(
                    pdb_path=pdb_path,
                    chains=chains,
                    sh3_protein_id=sh3_protein_id,
                    partner_protein_id=partner_protein_id,
                    sh3_chain_id=sh3_chain_id,
                    partner_chain_id=partner_chain_id,
                    sh3_annotation=sh3_ann,
                    distance_cutoff=distance_cutoff,
                    contact_gap=contact_gap,
                    window_size=window_size,
                    plddt_cutoff=plddt_cutoff,
                    min_partner_contacts=min_partner_contacts,
                    min_sh3_contacts=min_sh3_contacts,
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
        "min_sh3_contacts": min_sh3_contacts,
        "max_structured_residues_in_window": max_structured_residues,
        "structured_secondary_structure_codes": sorted(STRUCTURED_SS_CODES),
        "secondary_structure_table": str(secondary_structure_table) if secondary_structure_table else None,
        "allow_missing_secondary_structure": allow_missing_secondary_structure,
        "drop_sparse": drop_sparse,
        "protein_chain_mapping": id_to_chain,
        "sh3_domain_analyses": [asdict(analysis) for analysis in analyses],
    }


# =========================
# Output helpers
# =========================


def save_json(result: Dict[str, Any], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)



def format_fasta_header(analysis: Dict[str, Any], seg: Dict[str, Any]) -> str:
    plddt_val = seg.get("mean_contacted_residue_plddt")
    plddt_str = "NA" if plddt_val is None else f"{plddt_val:.2f}"
    structural_label = seg.get("structural_context_label", "NA").replace("/", "-").replace(" ", "_")
    return (
        f">{analysis['sh3_protein_id']}_SH3{analysis['sh3_index']}_"
        f"{analysis['partner_protein_id']}_medianAnchor{seg['anchor_residue']}_"
        f"win{seg['window_start']}-{seg['window_end']}_{plddt_str}_"
        f"pc{seg['n_contacted_residues_in_window']}_sc{seg['n_pocket_fingerprint_sh3_residues']}_"
        f"ss{seg.get('n_structured_residues_in_window', 'NA')}_{structural_label}"
    )



def save_fasta(result: Dict[str, Any], output_path: Path) -> bool:
    lines = []
    for analysis in result.get("sh3_domain_analyses", []):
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
    print(f"Minimum SH3 fingerprint residues: {result['min_sh3_contacts']}")
    print(f"Max structured secondary-structure residues per window: {result['max_structured_residues_in_window']}")
    print(f"Structured secondary-structure codes: {result['structured_secondary_structure_codes']}")
    print(f"Allow missing secondary structure: {result['allow_missing_secondary_structure']}")
    print(f"Drop sparse segments: {result['drop_sparse']}")
    print(f"Protein-chain mapping: {result['protein_chain_mapping']}")

    analyses = result.get("sh3_domain_analyses", [])
    if not analyses:
        print("\nNo SH3 domain analyses produced.")
        return

    for analysis in analyses:
        print("\n" + "=" * 72)
        print(
            f"SH3 protein {analysis['sh3_protein_id']} (chain {analysis['sh3_chain_id']}) | "
            f"{analysis['sh3_label']} {analysis['sh3_start']}-{analysis['sh3_end']}"
        )
        print(
            f"Partner protein {analysis['partner_protein_id']} (chain {analysis['partner_chain_id']})"
        )
        print(f"Total SH3-partner residue contacts: {analysis['n_sh3_partner_contacts']}")
        print(f"Partner residues contacting SH3: {analysis['partner_contact_residues']}")
        print(f"Mean SH3 contact pLDDT: {analysis['mean_sh3_contact_plddt']}")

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
            print(f"      Pocket fingerprint (SH3 residues): {seg['pocket_fingerprint_sh3_residues']}")


# =========================
# CLI
# =========================


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Unbiased SH3 structural discovery from AlphaFold multimer PDBs: "
            "extract median-anchor-centered partner windows with external PyDSSP-table filtering and save JSON + FASTA outputs."
        )
    )
    parser.add_argument("input", help="Input PDB file, e.g. p11710_p38842.pdb")
    parser.add_argument(
        "--annotations",
        required=True,
        help="Path to cleaned SH3 annotation TSV (e.g. sh3_domain_annotations.tsv)",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=5.0,
        help="Heavy-atom distance cutoff in Å. Default: 5.0",
    )
    parser.add_argument(
        "--contact-gap",
        type=int,
        default=2,
        help="Maximum residue gap to group partner contacted residues into one contact segment. Default: 2",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=11,
        help="Fixed extraction window size centered on anchor residue. Default: 11",
    )
    parser.add_argument(
        "--plddt-cutoff",
        type=float,
        default=45.0,
        help="Minimum mean contacted residue pLDDT required to keep a segment. Default: 45",
    )
    parser.add_argument(
        "--min-partner-contacts",
        type=int,
        default=2,
        help="Minimum number of contacted partner residues that must fall inside the extracted window. Default: 2",
    )
    parser.add_argument(
        "--min-sh3-contacts",
        type=int,
        default=3,
        help="Minimum number of unique SH3 residues in the pocket fingerprint. Default: 3",
    )
    parser.add_argument(
        "--max-structured-residues",
        type=int,
        default=3,
        help="Maximum number of H/E PyDSSP secondary-structure residues allowed in an extracted window. Default: 3",
    )
    parser.add_argument(
        "--secondary-structure-table",
        help=(
            "Path to external PyDSSP secondary-structure annotations. Can be a directory "
            "of per-model <model>.ss.csv files, one combined .csv/.tsv, or one .parquet file."
        ),
    )
    parser.add_argument(
        "--allow-missing-secondary-structure",
        action="store_true",
        help="Continue with unknown secondary-structure codes if the model is missing from the table.",
    )
    parser.add_argument(
        "--drop-sparse",
        action="store_true",
        help="If set, discard sparse-contact segments instead of keeping them with a sparse label.",
    )
    parser.add_argument(
        "--sh3-protein",
        help="Optional: explicitly choose which protein ID in the pair contains the SH3 domain",
    )
    parser.add_argument(
        "--sh3-index",
        type=int,
        help="Optional: restrict analysis to one SH3 domain index for multi-SH3 proteins",
    )
    parser.add_argument(
        "--output",
        help="Optional output JSON path. Default: input_file.with_suffix('.sh3_median_anchor_segments_v5.json')",
    )
    parser.add_argument(
        "--fasta-output",
        help="Optional output FASTA path. Default: same stem as JSON, suffix '.fasta'",
    )
    return parser



def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    pdb_path = Path(args.input)
    if not pdb_path.exists():
        raise FileNotFoundError(f"Input file not found: {pdb_path}")

    annotation_tsv = Path(args.annotations)
    if not annotation_tsv.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_tsv}")

    result = analyze_pdb_v5(
        pdb_path=pdb_path,
        annotation_tsv=annotation_tsv,
        distance_cutoff=args.cutoff,
        contact_gap=args.contact_gap,
        window_size=args.window_size,
        plddt_cutoff=args.plddt_cutoff,
        min_partner_contacts=args.min_partner_contacts,
        min_sh3_contacts=args.min_sh3_contacts,
        max_structured_residues=args.max_structured_residues,
        secondary_structure_table=Path(args.secondary_structure_table) if args.secondary_structure_table else None,
        allow_missing_secondary_structure=args.allow_missing_secondary_structure,
        drop_sparse=args.drop_sparse,
        sh3_protein_override=args.sh3_protein,
        sh3_index_override=args.sh3_index,
    )

    print_human_readable_summary(result)

    json_out = Path(args.output) if args.output else pdb_path.with_suffix(".sh3_median_anchor_segments_v5.json")
    fasta_out = Path(args.fasta_output) if args.fasta_output else json_out.with_suffix(".fasta")

    save_json(result, json_out)
    wrote_fasta = save_fasta(result, fasta_out)

    print(f"\nSaved JSON summary to: {json_out}")
    if wrote_fasta:
        print(f"Saved FASTA output to: {fasta_out}")
    else:
        print("No candidate segments passed filters; FASTA not written.")


if __name__ == "__main__":
    main()
