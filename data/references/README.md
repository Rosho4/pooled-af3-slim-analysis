# Experimental reference PDB 1SSH

Run from repository root:

```bash
python analysis/utilities/prepare_reference.py --output-dir data/references
```

Or download the original coordinate file from https://www.rcsb.org/structure/1SSH and run:

```bash
python analysis/utilities/prepare_reference.py --input /path/to/1SSH.pdb --output-dir data/references
```

The PDB contains **chain A = SH3 domain** and **chain B = peptide**. The script creates separate `S` and `P` chains as used in the MSc thesis. The parser verifies residue counts and preserves original coordinates. This repository starter does not bundle experimental 1SSH coordinates because the build environment could not retrieve the file from RCSB.
