from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


