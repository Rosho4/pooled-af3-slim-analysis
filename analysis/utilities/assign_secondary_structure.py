#!/usr/bin/env python3
"""Assign original-study PyDSSP ss3 labels to the chains of a single pair PDB.

Needs optional `pip install pydssp`. Missing-backbone residues have no assignment.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

def assign(pdb_path: Path, output_dir: Path) -> Path:
    try:
        import pydssp
    except ImportError as exc:
        raise SystemExit("Install the optional PyDSSP dependency: pip install pydssp") from exc
    model=PDBParser(QUIET=True).get_structure(pdb_path.stem,str(pdb_path))[0]
    rows=[]
    for chain in model:
        residues=[]
        coords=[]
        for residue in chain:
            if residue.id[0] != " ":
                continue
            if all(atom in residue for atom in ("N","CA","C","O")):
                residues.append(residue)
                coords.append([residue[a].coord for a in ("N","CA","C","O")])
        if not coords:
            continue
        ss=pydssp.assign(np.asarray(coords,dtype=float),out_type="c3")
        for residue,ss_code in zip(residues,ss):
            rows.append({"model":pdb_path.stem,"chain":chain.id,
                "residue_number":int(residue.id[1]),"residue_name":residue.resname,
                "ss3":str(ss_code),"is_structured":str(ss_code) in {"H","E"}})
    if not rows:
        raise ValueError(f"No assignable backbone residues in {pdb_path}")
    output_dir.mkdir(parents=True,exist_ok=True)
    out=output_dir/f"{pdb_path.stem}.ss.csv"
    pd.DataFrame(rows).to_csv(out,index=False)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdb",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,default=Path("data/secondary_structure"))
    a=p.parse_args()
    print(assign(a.pdb,a.output_dir))

if __name__=="__main__":
    main()
