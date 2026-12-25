from pathlib import Path
import pandas as pd

# Folder containing your per-model secondary-structure files
INPUT_FOLDER = Path(
    "/Users/rosho/Library/CloudStorage/OneDrive-ETHZurich/ETH/MSc/Master Thesis/Data/secondary_structure_pydssp"
)

# Output files will be written inside the same folder
OUTPUT_CSV = INPUT_FOLDER / "ALL_MODELS_secondary_structure_merged.csv"
PROBLEM_LOG = INPUT_FOLDER / "merge_problem_files.txt"
SUMMARY_LOG = INPUT_FOLDER / "merge_summary.txt"

# Expected columns in every table
EXPECTED_COLUMNS = [
    "model",
    "chain",
    "residue_number",
    "insertion_code",
    "residue_name",
    "ss3",
    "is_structured",
]

# File types to merge. Your files look like .ss, but this also accepts .csv and .txt.
EXTENSIONS_TO_READ = {".ss", ".csv", ".txt", ".tsv"}

# Names to ignore, so the script does not accidentally re-merge its own output
IGNORE_NAMES = {
    OUTPUT_CSV.name,
    PROBLEM_LOG.name,
    SUMMARY_LOG.name,
    "merge_column_differences.txt",
    "merged_secondary_structure_pydssp.csv",
}


def read_table_safely(path: Path) -> pd.DataFrame:
    """
    Reads a table even if it is comma-separated, tab-separated, or whitespace-separated.
    Then normalizes the columns to the expected structure.
    """
    attempts = [
        {"sep": ","},          # normal CSV
        {"sep": "\t"},         # tab-separated
        {"sep": r"\s+"},       # whitespace-separated
    ]

    last_error = None

    for kwargs in attempts:
        try:
            df = pd.read_csv(
                path,
                engine="python",
                dtype="string",
                keep_default_na=False,
                **kwargs,
            )

            # Clean possible spaces in column names
            df.columns = [str(c).strip() for c in df.columns]

            # Accept file only if it contains the important columns
            if set(EXPECTED_COLUMNS).issubset(set(df.columns)):
                return df

            # Sometimes files have no proper header, but exactly 7 columns
            if len(df.columns) == len(EXPECTED_COLUMNS):
                df.columns = EXPECTED_COLUMNS
                return df

        except Exception as e:
            last_error = e

    raise ValueError(f"Could not read {path.name}. Last error: {last_error}")


def main():
    if not INPUT_FOLDER.exists():
        raise SystemExit(f"Input folder does not exist:\n{INPUT_FOLDER}")

    files = sorted(
        f for f in INPUT_FOLDER.iterdir()
        if f.is_file()
        and f.suffix.lower() in EXTENSIONS_TO_READ
        and f.name not in IGNORE_NAMES
        and not f.name.startswith("ALL_MODELS_")
    )

    print(f"Found {len(files):,} files to merge")

    if not files:
        raise SystemExit("No .ss, .csv, .txt, or .tsv files found to merge.")

    # Remove old output so we start clean
    if OUTPUT_CSV.exists():
        OUTPUT_CSV.unlink()

    total_rows = 0
    merged_files = 0
    problem_files = []
    first_write = True

    for i, path in enumerate(files, start=1):
        try:
            df = read_table_safely(path)

            # Keep only the expected biological columns, in the correct order.
            # Extra accidental columns are ignored, not allowed to break the merge.
            df = df[EXPECTED_COLUMNS].copy()

            # Add traceability columns so no information is lost
            df.insert(0, "source_file", path.name)
            df.insert(1, "source_stem", path.stem)

            # Make residue numbers numeric when possible, but keep missing values safe
            df["residue_number"] = pd.to_numeric(df["residue_number"], errors="coerce").astype("Int64")

            # Add a row index inside each source file, useful for checking original order
            df.insert(2, "row_in_source_file", range(1, len(df) + 1))

            df.to_csv(
                OUTPUT_CSV,
                mode="w" if first_write else "a",
                header=first_write,
                index=False,
            )

            first_write = False
            total_rows += len(df)
            merged_files += 1

            if i % 500 == 0:
                print(f"Processed {i:,}/{len(files):,} files | merged rows: {total_rows:,}")

        except Exception as e:
            problem_files.append((path.name, str(e)))
            print(f"Problem with {path.name}: {e}")

    with open(SUMMARY_LOG, "w") as f:
        f.write(f"Files found: {len(files)}\n")
        f.write(f"Files merged: {merged_files}\n")
        f.write(f"Problem files: {len(problem_files)}\n")
        f.write(f"Total rows written: {total_rows}\n")
        f.write(f"Output CSV: {OUTPUT_CSV}\n")

    if problem_files:
        with open(PROBLEM_LOG, "w") as f:
            for name, error in problem_files:
                f.write(f"{name}\t{error}\n")

    print("\nDONE")
    print(f"Merged files: {merged_files:,}")
    print(f"Problem files: {len(problem_files):,}")
    print(f"Total rows written: {total_rows:,}")
    print(f"Output file:\n{OUTPUT_CSV}")
    print(f"Summary log:\n{SUMMARY_LOG}")
    if problem_files:
        print(f"Problem log:\n{PROBLEM_LOG}")


if __name__ == "__main__":
    main()
