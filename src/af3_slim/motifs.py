"""Configurable, **post-extraction** sequence motif scanning.

The structural candidate pipeline does NOT use this module to decide which
peptides to retain. Pattern matching is deliberately a separate downstream
analysis, preserving the scientific ordering used in the MSc thesis.
"""
from __future__ import annotations

from collections import Counter
import json
import re
from typing import Mapping

import pandas as pd


def patterns_from_config(config: dict) -> dict[str, str]:
    """Read named regular expressions, e.g. PxxP: 'P..P' from YAML."""
    motifs = config.get('motifs')
    if not isinstance(motifs, dict) or not motifs:
        raise ValueError('Configuration must contain a nonempty motifs mapping')
    patterns = {}
    for name, pattern in motifs.items():
        if not isinstance(name, str) or not isinstance(pattern, str):
            raise TypeError('Motif labels and regex patterns must be strings')
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f'Invalid motif pattern {name}: {pattern}') from exc
        patterns[name] = pattern
    return patterns


def match_motifs(sequence: str, patterns: Mapping[str, str]) -> list[str]:
    """Return all named matches anywhere within one candidate segment."""
    if not isinstance(sequence, str):
        raise TypeError('window_sequence must be a string')
    return [name for name, pattern in patterns.items() if re.search(pattern, sequence)]


def annotate_candidates(
    candidates: pd.DataFrame,
    patterns: Mapping[str, str],
    *,
    verify_existing: bool = True,
) -> pd.DataFrame:
    """Annotate segment-level rows and optionally check saved thesis labels.

    Output fields match archived SH3 column naming for easy parity tests.
    All original columns, including AF3 pairscore, are retained.
    """
    if 'window_sequence' not in candidates.columns:
        raise ValueError('Missing required input column: window_sequence')
    if candidates['window_sequence'].isna().any():
        raise ValueError('window_sequence contains missing values')
    out = candidates.copy()
    hits = [match_motifs(s, patterns) for s in out['window_sequence']]
    positive = pd.Series([bool(h) for h in hits], index=out.index, dtype=bool)
    named = pd.Series([';'.join(h) for h in hits], index=out.index, dtype=str)
    if verify_existing:
        if 'has_sh3_like_motif' in out.columns:
            existing = out['has_sh3_like_motif']
            # CSV read with pandas normally gives bool. Prevent treating the
            # text 'False' as truthy for other callers.
            existing = existing.map(lambda v: str(v).strip().lower() == 'true')
            mismatches = existing.ne(positive)
            if mismatches.any():
                raise ValueError(f'{int(mismatches.sum())} motif labels differ from archived input')
        if 'motif_hits_str' in out.columns:
            old = out['motif_hits_str'].fillna('').astype(str)
            mismatches = old.ne(named)
            if mismatches.any():
                raise ValueError(f'{int(mismatches.sum())} motif-hit descriptions differ from archived input')
    out['motif_hits'] = [repr(h) for h in hits]
    out['motif_hits_str'] = named.replace('', pd.NA)
    out['has_sh3_like_motif'] = positive
    return out


def candidate_summary(candidates: pd.DataFrame, patterns: Mapping[str, str]) -> dict:
    """Summarize units explicitly to avoid conflating pairs with partners."""
    hits = [match_motifs(s, patterns) for s in candidates['window_sequence']]
    totals = Counter(name for group in hits for name in group)
    n = len(candidates)
    positives = sum(bool(group) for group in hits)
    result = {
        'total_candidate_segments': n,
        'motif_positive_segments': positives,
        'motif_negative_segments': n - positives,
        'motif_positive_fraction': (positives / n if n else None),
        'per_motif_match_counts': {k: totals[k] for k in patterns},
    }
    for key, name in (
        ('distinct_model_ids', 'model_name'),
        ('distinct_partner_proteins', 'partner_protein_id'),
        ('distinct_domain_proteins', 'sh3_protein_id'),
    ):
        if name in candidates:
            result[key] = int(candidates[name].nunique())
    return result
