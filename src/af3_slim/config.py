"""Load per-domain analysis configuration (scientifically conservative)."""
from pathlib import Path
from typing import Any
import yaml

REQUIRED = {"family", "annotations", "interface", "segments", "filters"}

def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not REQUIRED.issubset(config):
        raise ValueError(f"Invalid configuration; required sections: {sorted(REQUIRED)}")
    # Resolve annotation path relative to project root (location of configs/).
    project_root = path.resolve().parent.parent
    ann = Path(config["annotations"])
    config["annotations"] = ann if ann.is_absolute() else project_root / ann
    return config

def extraction_kwargs(config: dict[str, Any], ss_file: Path) -> dict[str, Any]:
    interface = config["interface"]
    segments = config["segments"]
    filters = config["filters"]
    if segments.get("anchor", "median_contact") != "median_contact":
        raise ValueError("Only the thesis-validated median_contact anchor is implemented")
    return {
        "distance_cutoff": float(interface["distance_cutoff_angstrom"]),
        "contact_gap": int(interface["contact_gap_residues"]),
        "window_size": int(segments["window_length"]),
        "plddt_cutoff": float(filters["min_contact_segment_plddt"]),
        "min_partner_contacts": int(segments["min_partner_contact_residues"]),
        "min_domain_contacts": int(segments["min_distinct_domain_contact_residues"]),
        "max_structured_residues": int(filters["max_helix_strand_residues"]),
        "secondary_structure_table": ss_file,
        "allow_missing_secondary_structure": False,
        "drop_sparse": bool(filters.get("drop_sparse", True)),
    }
