"""Main reproducibility check: one genuine AF3 pair must match thesis v5."""
import json
from pathlib import Path

from af3_slim.config import load_config, extraction_kwargs
from af3_slim.pipeline import analyze_pdb_v5

ROOT = Path(__file__).resolve().parents[1]


def _normalize(obj):
    # Refactored output uses generic `domain_*` instead of legacy `sh3_*`;
    # ignore only machine-specific filesystem locations.
    if isinstance(obj, dict):
        return {
            k.replace("sh3_domain", "domain").replace("sh3", "domain"): _normalize(v)
            for k, v in obj.items()
            if k not in {"input_file", "secondary_structure_table"}
        }
    if isinstance(obj, list):
        return [_normalize(item) for item in obj]
    return obj


def test_example_matches_original_thesis_output():
    pdb = ROOT / "data/sample_pairs/p32793_p53933.pdb"
    ss = ROOT / "data/secondary_structure/p32793_p53933.ss.csv"
    original = json.loads((ROOT / "data/expected_outputs/p32793_p53933.v5.json").read_text())
    config = load_config(ROOT / "configs/sh3.yaml")
    current = analyze_pdb_v5(pdb, config["annotations"], **extraction_kwargs(config, ss))

    # Check scientific parity across all archived fields, not only sequence.
    assert _normalize(current) == _normalize(original)
    peptide = current["domain_analyses"][0]["candidate_segments"][0]
    assert peptide["window_sequence"] == "VAPPPLPNRQL"
    assert (peptide["window_start"], peptide["window_end"], peptide["anchor_residue"]) == (505, 515, 510)
