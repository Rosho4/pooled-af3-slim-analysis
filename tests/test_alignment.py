"""Two small geometry checks; no experimental binding claim without real 1SSH."""
from pathlib import Path
import numpy as np

from af3_slim.alignment import (
    RigidTransform, crop_chain_to_pdb, ca_coordinates,
    parse_usalign_matrix, transform_pdb_coordinates,
)
from af3_slim.localization import ca_centroid, peptide_localization

ROOT = Path(__file__).resolve().parents[1]


def test_usalign_matrix_and_peptide_centroid(tmp_path):
    # Verify rotation/translation convention from the original US-align notebook.
    matrix = tmp_path / "matrix.txt"
    matrix.write_text("0 4.0 0 -1 0\n1 5.0 1 0 0\n2 6.0 0 0 1\n")
    t = parse_usalign_matrix(matrix)
    np.testing.assert_allclose(t.apply(np.array([[1., 2., 3.]])), [[2., 6., 9.]])
    ca = np.array([[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]])
    np.testing.assert_allclose(ca_centroid(ca), [2., 0., 0.])


def test_real_peptide_crop_moves_with_domain_transform(tmp_path):
    # Engineering test on the genuine predicted pair, using a known translation.
    # The input peptide itself is a *test reference*, NOT experimental 1SSH.
    pdb = ROOT / "data/sample_pairs/p32793_p53933.pdb"
    domain = tmp_path / "domain.pdb"
    peptide = tmp_path / "peptide.pdb"
    moved = tmp_path / "moved.pdb"
    assert crop_chain_to_pdb(pdb, "A", domain, new_chain_id="S", start=409, end=468) == 60
    assert crop_chain_to_pdb(pdb, "B", peptide, new_chain_id="P", start=505, end=515) == 11
    assert ca_coordinates(domain, chain_id="S").shape == (60, 3)
    delta = np.array([10., -4., 2.])
    transform_pdb_coordinates(peptide, moved, RigidTransform(np.eye(3), delta), chain_id="P")
    np.testing.assert_allclose(
        ca_coordinates(moved, chain_id="P"), ca_coordinates(peptide, chain_id="P") + delta, atol=.002,
    )
    expected = np.linalg.norm(delta)
    assert np.isclose(peptide_localization(moved, peptide)["distance_to_reference_angstrom"], expected, atol=.002)
