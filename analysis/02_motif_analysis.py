#!/usr/bin/env python3
"""Annotate candidate segments with domain-specific motif regexes.

Motif labels are applied *after* geometric extraction; never used as filters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from af3_slim.config import load_config
from af3_slim.motifs import annotate_candidates, candidate_summary, patterns_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Consolidated candidate CSV, or archived full table')
    parser.add_argument('--config', default='configs/sh3.yaml', type=Path)
    parser.add_argument('--output', required=True, type=Path, help='Annotated output CSV')
    parser.add_argument('--summary', required=True, type=Path, help='Summary statistics JSON')
    parser.add_argument('--no-verify-existing', action='store_true', help='Do not compare pre-existing motif labels')
    args = parser.parse_args()

    config = load_config(args.config)
    patterns = patterns_from_config(config)
    original = pd.read_csv(args.input)
    annotated = annotate_candidates(original, patterns, verify_existing=not args.no_verify_existing)
    summary = candidate_summary(annotated, patterns)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    annotated.to_csv(args.output, index=False)
    args.summary.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Saved {args.output}')
    print(f'Saved {args.summary}')


if __name__ == '__main__':
    main()
