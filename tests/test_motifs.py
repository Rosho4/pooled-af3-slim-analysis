"""Small sequence check: motif labels match the thesis-derived table."""
from pathlib import Path
import pandas as pd

from af3_slim.config import load_config
from af3_slim.motifs import annotate_candidates, candidate_summary, match_motifs, patterns_from_config

ROOT = Path(__file__).resolve().parents[1]


def test_sh3_motifs_match_thesis_counts():
    patterns = patterns_from_config(load_config(ROOT / "configs/sh3.yaml"))
    assert match_motifs("VAPPPLPNRQL", patterns) == ["PxxP", "class_II_PxxPxRK"]
    table = pd.read_csv(ROOT / "data/processed/sh3_full_candidate_segments_with_motifs_v5.csv")
    annotated = annotate_candidates(table, patterns, verify_existing=True)
    counts = candidate_summary(annotated, patterns)
    assert counts["total_candidate_segments"] == 2580
    assert counts["motif_positive_segments"] == 318
    assert counts["motif_negative_segments"] == 2262
