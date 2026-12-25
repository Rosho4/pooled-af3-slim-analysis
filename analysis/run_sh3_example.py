#!/usr/bin/env python3
"""One-command public SH3 case study: real AF3 pair -> motif -> 1SSH localization.

Requires an installed US-align executable. If 1SSH is unavailable locally, it is
fetched from RCSB. No surrogate structure is ever used for biological output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from af3_slim.references import download_1ssh, prepare_1ssh_reference


def run(script: str, *args: object) -> None:
    command = [sys.executable, str(Path(__file__).parent / script), *map(str, args)]
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usalign", required=True, help="Path to installed US-align executable")
    parser.add_argument("--reference-pdb", type=Path, help="Existing experimental 1SSH PDB (optional)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sh3_example"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pdb = root / "data/sample_pairs/p32793_p53933.pdb"
    config = root / "configs/sh3.yaml"
    ss = root / "data/secondary_structure/p32793_p53933.ss.csv"
    extraction = output / "extraction"
    analysis = output / "analysis"
    reference_dir = output / "reference"
    reference_dir.mkdir(parents=True, exist_ok=True)

    # Fail early and honestly if the biological reference is unavailable.
    reference_pdb = args.reference_pdb or reference_dir / "1SSH.pdb"
    if args.reference_pdb is None:
        reference_pdb = download_1ssh(reference_pdb)
    meta = prepare_1ssh_reference(reference_pdb, reference_dir)
    print(f"Validated experimental 1SSH: {meta['domain_ca_count']} domain CA, "
          f"{meta['peptide_ca_count']} peptide CA", flush=True)

    run("01_extract_interfaces.py", "--pdb", pdb, "--config", config,
        "--ss", ss, "--output-dir", extraction)
    segments = analysis / "candidate_segments.csv"
    run("utilities/consolidate_segments.py", "--json-dir", extraction, "--output", segments)
    motifs = analysis / "motifs.csv"
    run("02_motif_analysis.py", "--input", segments, "--config", config,
        "--output", motifs, "--summary", analysis / "motif_counts.json")
    run("03_structural_localization.py", "--pdb", pdb, "--config", config,
        "--segments", segments, "--reference-pdb", reference_pdb,
        "--usalign", args.usalign, "--output-dir", output / "localization")
    localization = json.loads((output / "localization/localization.json").read_text())
    print("\nSH3 thesis example finished.\n")
    print(f"Candidate: {localization['window_sequence']}")
    print(f"Cα-centroid distance to experimental peptide: "
          f"{localization['distance_to_reference_angstrom']:.3f} Å")
    print(f"Open {output / 'localization/view_localization.cxc'} with ChimeraX")


if __name__ == "__main__":
    main()
