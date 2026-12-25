"""Fetch, validate and split an experimental protein-peptide PDB reference.

The thesis used 1SSH: original RCSB domain chain A and peptide chain B,
renamed S (domain) and P (peptide) for the alignment workflow.
A fake or predicted reference is never substituted when retrieval fails.
"""
from __future__ import annotations

from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import json

from .alignment import ca_coordinates, crop_chain_to_pdb


PDB_1SSH_URL = "https://files.rcsb.org/download/1SSH.pdb"


def validate_reference_pdb(path: Path, domain_chain: str = "A", peptide_chain: str = "B") -> dict:
    """Ensure the input has the two *distinct* protein chains and real coordinates."""
    if domain_chain == peptide_chain:
        raise ValueError("Domain and peptide must use distinct input chains")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    if b"ATOM  " not in raw or len(raw) < 1_000:
        raise ValueError(f"Not a valid coordinate-bearing PDB file: {path}")
    domain = ca_coordinates(path, chain_id=domain_chain)
    peptide = ca_coordinates(path, chain_id=peptide_chain)
    if len(domain) < 35 or not (8 <= len(peptide) <= 30):
        raise ValueError(
            f"Reference chains do not resemble an SH3 + peptide complex: "
            f"{domain_chain} has {len(domain)} Cα, {peptide_chain} has {len(peptide)} Cα"
        )
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "domain_chain": domain_chain,
        "peptide_chain": peptide_chain,
        "domain_ca_count": int(len(domain)),
        "peptide_ca_count": int(len(peptide)),
    }


def download_1ssh(destination: Path, *, timeout: float = 30, overwrite: bool = False) -> Path:
    """Download 1SSH coordinates from RCSB on a network-connected machine.

    Network errors are surfaced explicitly; no synthetic replacement is made.
    """
    destination = Path(destination)
    if destination.exists() and not overwrite:
        validate_reference_pdb(destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    req = Request(PDB_1SSH_URL, headers={"User-Agent": "af3-slim-thesis-companion/0.1"})
    try:
        with urlopen(req, timeout=timeout) as response:
            data = response.read()
    except Exception as exc:
        raise RuntimeError(
            f"Could not download experimental 1SSH coordinates from {PDB_1SSH_URL}. "
            "Download that PDB in a browser and rerun with --input PATH."
        ) from exc
    if b"ATOM  " not in data or len(data) < 1_000:
        raise RuntimeError("RCSB response does not contain a valid PDB coordinate file")
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(data)
    try:
        validate_reference_pdb(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def prepare_1ssh_reference(
    input_pdb: Path,
    output_dir: Path,
    *,
    domain_chain: str = "A",
    peptide_chain: str = "B",
) -> dict:
    """Split a PDB experimentally resolved domain/peptide into S/P files."""
    input_pdb = Path(input_pdb)
    output_dir = Path(output_dir)
    metadata = validate_reference_pdb(input_pdb, domain_chain, peptide_chain)
    output_dir.mkdir(parents=True, exist_ok=True)
    domain_out = output_dir / "1SSH_reference_SH3_domain_chain_S.pdb"
    peptide_out = output_dir / "1SSH_reference_peptide_chain_P.pdb"
    n_domain = crop_chain_to_pdb(input_pdb, domain_chain, domain_out, new_chain_id="S")
    n_peptide = crop_chain_to_pdb(input_pdb, peptide_chain, peptide_out, new_chain_id="P")
    # Re-parse cropped files rather than merely trusting counts from the source.
    if len(ca_coordinates(domain_out, chain_id="S")) != metadata["domain_ca_count"]:
        raise RuntimeError("Domain chain split lost Cα coordinates")
    if len(ca_coordinates(peptide_out, chain_id="P")) != metadata["peptide_ca_count"]:
        raise RuntimeError("Peptide chain split lost Cα coordinates")
    metadata.update({
        "pdb_id": "1SSH",
        "original_pdb": str(input_pdb),
        "domain_split_pdb": str(domain_out),
        "peptide_split_pdb": str(peptide_out),
        "domain_residue_count": n_domain,
        "peptide_residue_count": n_peptide,
        "source": "https://www.rcsb.org/structure/1SSH",
        "note": "RCSB source chain A renamed S; chain B renamed P. No residue renumbering.",
    })
    (output_dir / "1SSH_reference_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
