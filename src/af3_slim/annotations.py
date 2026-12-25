from __future__ import annotations

from pathlib import Path
from collections import defaultdict
from typing import Dict, List
import csv
from .models import DomainAnnotation

def load_domain_annotations(tsv_path: Path) -> Dict[str, List[DomainAnnotation]]:
    annotations: Dict[str, List[DomainAnnotation]] = defaultdict(list)

    with tsv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"protein_id", "domain_index", "domain_label", "domain_start", "domain_end"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Annotation file missing columns: {sorted(missing)}")

        for row in reader:
            protein_id = row["protein_id"].strip().lower()
            annotations[protein_id].append(
                DomainAnnotation(
                    protein_id=protein_id,
                    domain_index=int(row["domain_index"]),
                    domain_label=row["domain_label"].strip(),
                    domain_start=int(row["domain_start"]),
                    domain_end=int(row["domain_end"]),
                    source_entry=row.get("source_entry", "").strip() or None,
                )
            )

    for protein_id in annotations:
        annotations[protein_id].sort(key=lambda x: (x.domain_start, x.domain_end, x.domain_index))

    return dict(annotations)


