import os

import numpy as np

import daltonproject as dp


def test_atombasis():
    ref_coordinates = np.array([
        [0.00000000, 0.00000000, 0.00000000],
        [1.7314309298043, 1.7314309298043, -1.7314309298043],
        [-1.7314309298043, 1.7314309298043, 1.7314309298043],
        [1.7314309298043, -1.7314309298043, 1.7314309298043],
        [-1.7314309298043, -1.7314309298043, -1.7314309298043],
    ])
    ref_basis_set = {'Mn': 'aug-cc-pVTZ-J', 'O': 'aug-cc-pVTZ-J'}
    ref_charge = -1
    molecule, basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/MnO4.mol'))
    assert np.all(abs(ref_coordinates - molecule.coordinates)) < 10**-12
    assert ref_charge == molecule.charge
    assert len(ref_basis_set) == len(basis.basis)
    for key in ref_basis_set:
        assert ref_basis_set[key] == basis.basis[key]
    molecule, basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/MnO4_generator.mol'))
    assert np.all(abs(ref_coordinates - molecule.coordinates)) < 10**-12
    assert ref_charge == molecule.charge
    assert len(ref_basis_set) == len(basis.basis)
    for key in ref_basis_set:
        assert ref_basis_set[key] == basis.basis[key]


def test_basis():
    ref_coordinates = np.array([
        [0.0, 0.0, -1.13698349],
        [0.0, 0.0, 1.13429162],
        [0.0, 1.76355276, -2.23208171],
        [0.0, -1.76355276, -2.23208171],
    ])
    ref_basis_set = 'aug-cc-pVTZ'
    ref_charge = 0
    molecule, basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Formaldehyde.mol'))
    assert np.all(abs(ref_coordinates - molecule.coordinates)) < 10**-12
    assert ref_charge == molecule.charge
    assert ref_basis_set == basis.basis
    molecule, basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Formaldehyde_generator.mol'))
    assert np.all(abs(ref_coordinates - molecule.coordinates)) < 10**-12
    assert ref_charge == molecule.charge
    assert ref_basis_set == basis.basis
