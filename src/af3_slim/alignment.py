"""Structural superposition helpers reconstructed from the thesis notebooks.

US-align fits *domain to domain*. The resulting rigid transform must be applied
unchanged to its associated peptide (never refit the peptide to the reference).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
from Bio.PDB import PDBParser, is_aa


@dataclass(frozen=True)
class RigidTransform:
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        r = np.asarray(self.rotation, dtype=float)
        t = np.asarray(self.translation, dtype=float)
        if r.shape != (3, 3) or t.shape != (3,):
            raise ValueError("Rigid transform must have 3x3 rotation and length-3 translation")
        if not np.isfinite(r).all() or not np.isfinite(t).all():
            raise ValueError("Non-finite values in rigid transform")
        if not np.allclose(r @ r.T, np.eye(3), atol=0.03) or not np.isclose(np.linalg.det(r), 1, atol=0.03):
            raise ValueError("US-align matrix is not approximately a proper rotation")
        object.__setattr__(self, "rotation", r)
        object.__setattr__(self, "translation", t)

    def apply(self, coordinates: np.ndarray) -> np.ndarray:
        """Apply the original US-align convention x_new = R @ x_old + t."""
        coords = np.asarray(coordinates, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("Coordinates must have shape (N, 3)")
        return coords @ self.rotation.T + self.translation


def parse_usalign_matrix(matrix_path: Path) -> RigidTransform:
    """Parse US-align's '-m' file, with numbered rows 0, 1, 2.

    Each numbered row contains: row_index, t[row], R[row,0:3].
    """
    rows: dict[int, list[float]] = {}
    for line in Path(matrix_path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            index = int(parts[0])
            if index not in (0, 1, 2):
                continue
            parsed = [float(value) for value in parts[1:5]]
        except ValueError:
            continue
        if index in rows:
            raise ValueError(f"Duplicate US-align matrix row: {index}")
        rows[index] = parsed
    if set(rows) != {0, 1, 2}:
        raise ValueError(f"US-align file {matrix_path} must contain matrix rows 0, 1, 2")
    ordered = [rows[i] for i in range(3)]
    return RigidTransform(
        rotation=np.asarray([row[1:] for row in ordered]),
        translation=np.asarray([row[0] for row in ordered]),
    )


def run_usalign(
    mobile_domain: Path,
    reference_domain: Path,
    executable: str,
    matrix_output: Path,
    log_output: Path,
) -> RigidTransform:
    """Align mobile predicted domain against reference domain; retain matrix."""
    matrix_output.parent.mkdir(parents=True, exist_ok=True)
    log_output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(executable), str(mobile_domain), str(reference_domain), "-m", str(matrix_output)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"US-align executable not found: {executable}. Install US-align and pass --usalign, "
            "or use --matrix-file with a matrix generated from the same domain/reference pair."
        ) from exc
    log_output.write_text(
        "COMMAND: " + " ".join(command) + "\n\nSTDOUT:\n" + result.stdout
        + "\nSTDERR:\n" + result.stderr,
        encoding="utf-8",
    )
    if result.returncode != 0 or not matrix_output.exists():
        raise RuntimeError(f"US-align failed (returncode {result.returncode}); see {log_output}")
    return parse_usalign_matrix(matrix_output)


def crop_chain_to_pdb(
    pdb_path: Path,
    original_chain_id: str,
    output_path: Path,
    *,
    new_chain_id: str,
    start: int | None = None,
    end: int | None = None,
) -> int:
    """Export a domain or peptide range from one pairwise PDB.

    Reading standard ATOM records directly preserves source residue numbering,
    insertion codes, coordinates, and atom values without costly whole-model
    copying. Both chain identifiers must be one character (PDB format).
    """
    if len(original_chain_id) != 1 or len(new_chain_id) != 1:
        raise ValueError("PDB chain IDs must be one character")
    pdb_path = Path(pdb_path)
    records: list[str] = []
    residues: set[tuple[int, str]] = set()
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM  ") or len(line) < 54 or line[21] != original_chain_id:
            continue
        if not is_aa(line[17:20].strip(), standard=True):
            continue
        try:
            resnum = int(line[22:26])
        except ValueError:
            continue
        if (start is not None and resnum < start) or (end is not None and resnum > end):
            continue
        residues.add((resnum, line[26]))
        records.append(line[:21] + new_chain_id + line[22:])
    if not residues:
        raise ValueError(f"No residues selected from {pdb_path}, chain {original_chain_id}, {start}:{end}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(records + ["TER", "END", ""]), encoding="utf-8")
    return len(residues)


def transform_pdb_coordinates(
    source_path: Path,
    output_path: Path,
    transform: RigidTransform,
    *,
    chain_id: str | None = None,
) -> None:
    """Move the entire cropped PDB by exactly the domain-derived rigid transform.

    Uses the thesis notebook's fixed-column formatting (3 decimal PDB coords).
    """
    if chain_id is not None and len(chain_id) != 1:
        raise ValueError("PDB chain ID must be one character")
    lines = []
    for line in Path(source_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        new_xyz = transform.apply(xyz.reshape(1, 3))[0]
        updated = line[:30] + "".join(f"{value:8.3f}" for value in new_xyz) + line[54:]
        if chain_id is not None:
            updated = updated[:21] + chain_id + updated[22:]
        lines.append(updated)
    if not lines:
        raise ValueError(f"No atoms found in {source_path}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines + ["TER", "END", ""]), encoding="utf-8")


def ca_coordinates(pdb_path: Path, *, chain_id: str | None = None) -> np.ndarray:
    """Read only C-alpha atoms; missing CA atoms are excluded."""
    model = next(PDBParser(QUIET=True).get_structure("ca", str(pdb_path)).get_models())
    if chain_id is not None and chain_id not in model:
        raise ValueError(f"Missing chain {chain_id} in {pdb_path}")
    chains = [model[chain_id]] if chain_id is not None else list(model.get_chains())
    coords = [
        residue["CA"].get_coord().astype(float)
        for chain in chains
        for residue in chain
        if is_aa(residue, standard=True) and "CA" in residue
    ]
    if not coords:
        raise ValueError(f"No peptide C-alpha positions found in {pdb_path}")
    return np.vstack(coords)
