import copy
import os
from typing import List

import numpy as np

import daltonproject as dp


def check_if_molecule_is_same(xyz_original: np.ndarray,
                              xyz_new: np.ndarray,
                              labels_original: List[str],
                              labels_new: List[str],
                              threshold: float = 10**-3) -> bool:
    """Checks if two molecules are identical within a threshold.

    Args:
      xyz_original: Molecule coordinates.
      xyz_new: Molecule coordinates.
      labels_original: Labels.
      labels_new: Labels.
      threshold: Threshold for molecules being identical.

    Returns:
      True, if the molecules are identical.
    """
    if len(xyz_original) != len(xyz_new):
        return False
    elif len(xyz_original) != len(labels_original):
        return False
    elif len(xyz_original) != len(labels_new):
        return False
    same_check = True
    atom_same_check = np.zeros(len(xyz_original))
    for i in range(len(xyz_original)):
        min_distance2 = 10**12
        for j in range(len(xyz_new)):
            if labels_original[i] != labels_new[j]:
                continue
            if atom_same_check[j] != 0:
                continue
            distance2 = np.sum((xyz_original[i] - xyz_new[j])**2)
            if distance2 < min_distance2:
                idx_closest = j
                min_distance2 = distance2
                if min_distance2**0.5 < threshold:
                    break
        if min_distance2**0.5 < threshold:
            atom_same_check[idx_closest] = 1
        else:
            same_check = False
            break
    return same_check


def test_c2v_different_orientations():
    """Test that different initial orientations of water leads to the same input.
    """
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/water_orientation1.xyz'), symmetry=True)
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/water_orientation1.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/water_orientation2.xyz'), symmetry=True)
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/water_orientation1.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/water_orientation3.xyz'), symmetry=True)
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/water_orientation1.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_c1_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/not_methanol.xyz'), symmetry=True)
    assert mol.point_group == 'C1'


def test_k_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/He.xyz'), symmetry=True)
    assert mol.point_group == 'K'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/He.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_cs_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Hypochloric_Acid.xyz'), symmetry=True)
    assert mol.point_group == 'Cs'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/S7-Sulfur.xyz'), symmetry=True)
    assert mol.point_group == 'Cs'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Quinoline.xyz'), symmetry=True)
    assert mol.point_group == 'Cs'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Quinoline.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_ci_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/meso-tartaric_acid.xyz'), symmetry=True)
    assert mol.point_group == 'Ci'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__),
                                       'data/staggered-1,2-Dibromo-1,2-dichloroethane.xyz'),
                      symmetry=True)
    assert mol.point_group == 'Ci'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(
        os.path.join(os.path.dirname(__file__), 'data/staggered-1,2-Dibromo-1,2-dichloroethane.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_c2_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/hydrogenperoxide.xyz'), symmetry=True)
    assert mol.point_group == 'C2'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/1,3-dichloroallene.xyz'), symmetry=True)
    assert mol.point_group == 'C2'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/half-chair-cyclopentane.xyz'), symmetry=True)
    assert mol.point_group == 'C2'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(
        os.path.join(os.path.dirname(__file__), 'data/half-chair-cyclopentane.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_c3_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/rotated-1,1,1-Trichloroethane.xyz'),
                      symmetry=True)
    assert mol.point_group == 'C3'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Triphenylmethane.xyz'), symmetry=True)
    assert mol.point_group == 'C3'


def test_d2_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Biphenyl.xyz'), symmetry=True)
    assert mol.point_group == 'D2'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Twistane.xyz'), symmetry=True)
    assert mol.point_group == 'D2'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Twistane.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d3_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/rotated-ethane.xyz'), symmetry=True)
    assert mol.point_group == 'D3'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    with open('tmp.mol') as f:
        for line in f:
            print(line, end='')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/rotated-ethane.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d5_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/rotated-ferrocene.xyz'), symmetry=True)
    assert mol.point_group == 'D5'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/rotated-ferrocene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d6_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/rotated-Bis(benzene)chromium.xyz'),
                      symmetry=True)
    assert mol.point_group == 'D6'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(
        os.path.join(os.path.dirname(__file__), 'data/rotated-Bis(benzene)chromium.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d8_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/rotated-uranocene.xyz'), symmetry=True)
    assert mol.point_group == 'D8'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/rotated-uranocene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_c2v_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/water.xyz'), symmetry=True)
    assert mol.point_group == 'C2v'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Squaric_Acid_Difluoride.xyz'), symmetry=True)
    assert mol.point_group == 'C2v'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Phenanthrene.xyz'), symmetry=True)
    assert mol.point_group == 'C2v'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Phenanthrene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_c3v_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Ammonia.xyz'), symmetry=True)
    assert mol.point_group == 'C3v'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/1-Azabicyclo[2.2.2]octane.xyz'),
                      symmetry=True)
    assert mol.point_group == 'C3v'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Sumanene.xyz'), symmetry=True)
    assert mol.point_group == 'C3v'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Sumanene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_c4v_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Brominepentafluoride.xyz'), symmetry=True)
    assert mol.point_group == 'C4v'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Sulfurchloridepentafluoride.xyz'),
                      symmetry=True)
    assert mol.point_group == 'C4v'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/9-Pentaborane.xyz'), symmetry=True)
    assert mol.point_group == 'C4v'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/9-Pentaborane.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_c5v_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Corannulene.xyz'), symmetry=True)
    assert mol.point_group == 'C5v'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Corannulene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_c2h_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/trans-1,2-Dichloroethylene.xyz'),
                      symmetry=True)
    assert mol.point_group == 'C2h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/s-trans-Butadiene.xyz'), symmetry=True)
    assert mol.point_group == 'C2h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Chrysene.xyz'), symmetry=True)
    assert mol.point_group == 'C2h'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Chrysene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_c3h_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Boric_Acid.xyz'), symmetry=True)
    assert mol.point_group == 'C3h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Tricyclo[3.3.3.0(1,5)]undecane.xyz'),
                      symmetry=True)
    assert mol.point_group == 'C3h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Bicyclo[3.3.3]undecane.xyz'), symmetry=True)
    assert mol.point_group == 'C3h'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__),
                                                         'data/Bicyclo[3.3.3]undecane.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d2h_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Ethylene.xyz'), symmetry=True)
    assert mol.point_group == 'D2h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Tricyclo[3.1.1.1(2,4)]octane.xyz'),
                      symmetry=True)
    assert mol.point_group == 'D2h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Dianthracene.xyz'), symmetry=True)
    assert mol.point_group == 'D2h'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Dianthracene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d3h_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Borontrifluoride.xyz'), symmetry=True)
    assert mol.point_group == 'D3h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Ironpentacarbonyl.xyz'), symmetry=True)
    assert mol.point_group == 'D3h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Triptycene.xyz'), symmetry=True)
    assert mol.point_group == 'D3h'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Triptycene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d4h_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/[Al4]2--Ion.xyz'), symmetry=True)
    assert mol.point_group == 'D4h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Xenontetrafluoride.xyz'), symmetry=True)
    assert mol.point_group == 'D4h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Squaric_Acid_Dianion.xyz'), symmetry=True)
    assert mol.point_group == 'D4h'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Squaric_Acid_Dianion.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d5h_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Iodineheptafluoride.xyz'), symmetry=True)
    assert mol.point_group == 'D5h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/eclipsed-Ferrocene.xyz'), symmetry=True)
    assert mol.point_group == 'D5h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/C70-Fullerene.xyz'), symmetry=True)
    assert mol.point_group == 'D5h'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/C70-Fullerene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d6h_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Benzene.xyz'), symmetry=True)
    assert mol.point_group == 'D6h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Superphane.xyz'), symmetry=True)
    assert mol.point_group == 'D6h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Cucurbit[6]uril.xyz'), symmetry=True)
    assert mol.point_group == 'D6h'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Cucurbit[6]uril.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d7h_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Tropylium_Cation.xyz'), symmetry=True)
    assert mol.point_group == 'D7h'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Tropylium_Cation.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d8h_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Cyclooctatetraene_Dianion.xyz'),
                      symmetry=True)
    assert mol.point_group == 'D8h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Sulflower.xyz'), symmetry=True)
    assert mol.point_group == 'D8h'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/eclipsed-Uranocene.xyz'), symmetry=True)
    assert mol.point_group == 'D8h'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/eclipsed-Uranocene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_d2d_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Allene.xyz'), symmetry=True)
    assert mol.point_group == 'D2d'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Cyclobutane.xyz'), symmetry=True)
    assert mol.point_group == 'D2d'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Cyclooctatetraene.xyz'), symmetry=True)
    assert mol.point_group == 'D2d'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Cyclooctatetraene.mol'))
    ref2_coordinates = copy.deepcopy(ref_molecule.coordinates)
    ref2_coordinates[:, 2] = -ref2_coordinates[:, 2]
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels) or check_if_molecule_is_same(
                                         molecule.coordinates, ref2_coordinates, molecule.labels, ref_molecule.labels)
    os.remove('tmp.mol')


def test_d3d_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/S6-Sulfur.xyz'), symmetry=True)
    assert mol.point_group == 'D3d'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/chair-Cyclohexane.xyz'), symmetry=True)
    assert mol.point_group == 'D3d'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Hexamethylbenzene.xyz'), symmetry=True)
    assert mol.point_group == 'D3d'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Hexamethylbenzene.mol'))
    ref2_coordinates = copy.deepcopy(ref_molecule.coordinates)
    ref2_coordinates[:, 2] = -ref2_coordinates[:, 2]
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels) or check_if_molecule_is_same(
                                         molecule.coordinates, ref2_coordinates, molecule.labels, ref_molecule.labels)
    os.remove('tmp.mol')


def test_d4d_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/S8-Sulfur.xyz'), symmetry=True)
    assert mol.point_group == 'D4d'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/S8-Sulfur.mol'))
    ref2_coordinates = copy.deepcopy(ref_molecule.coordinates)
    ref2_coordinates[:, 2] = -ref2_coordinates[:, 2]
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels) or check_if_molecule_is_same(
                                         molecule.coordinates, ref2_coordinates, molecule.labels, ref_molecule.labels)
    os.remove('tmp.mol')


def test_d5d_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/staggered-Ferrocene.xyz'), symmetry=True)
    assert mol.point_group == 'D5d'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/staggered-Ferrocene.mol'))
    ref2_coordinates = copy.deepcopy(ref_molecule.coordinates)
    ref2_coordinates[:, 2] = -ref2_coordinates[:, 2]
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels) or check_if_molecule_is_same(
                                         molecule.coordinates, ref2_coordinates, molecule.labels, ref_molecule.labels)
    os.remove('tmp.mol')


def test_d6d_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/staggered-Bis(benzene)chromium.xyz'),
                      symmetry=True)
    assert mol.point_group == 'D6d'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(
        os.path.join(os.path.dirname(__file__), 'data/staggered-Bis(benzene)chromium.mol'))
    ref2_coordinates = copy.deepcopy(ref_molecule.coordinates)
    ref2_coordinates[:, 2] = -ref2_coordinates[:, 2]
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels) or check_if_molecule_is_same(
                                         molecule.coordinates, ref2_coordinates, molecule.labels, ref_molecule.labels)
    os.remove('tmp.mol')


def test_d8d_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/staggered-Uranocene.xyz'), symmetry=True)
    assert mol.point_group == 'D8d'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/staggered-Uranocene.mol'))
    ref2_coordinates = copy.deepcopy(ref_molecule.coordinates)
    ref2_coordinates[:, 2] = -ref2_coordinates[:, 2]
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels) or check_if_molecule_is_same(
                                         molecule.coordinates, ref2_coordinates, molecule.labels, ref_molecule.labels)
    os.remove('tmp.mol')


def test_s4_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/1,3,5,7-Tetrachlorocyclooctatetraene.xyz'),
                      symmetry=True)
    assert mol.point_group == 'S4'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Tetrachloroneopentane.xyz'), symmetry=True)
    assert mol.point_group == 'S4'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Tetraphenylmethane.xyz'), symmetry=True)
    assert mol.point_group == 'S4'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Tetraphenylmethane.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_t_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/rotated-neopentane.xyz'), symmetry=True)
    assert mol.point_group == 'T'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/C60F36-Fullerene.xyz'), symmetry=True)
    assert mol.point_group == 'T'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/C60F36-Fullerene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_th_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/[Mg(H2O)6]2+-Ion.xyz'), symmetry=True)
    assert mol.point_group == 'Th'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/C60Br24-Bromofullerene.xyz'), symmetry=True)
    assert mol.point_group == 'Th'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__),
                                                         'data/C60Br24-Bromofullerene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_td_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Phosphorus.xyz'), symmetry=True)
    assert mol.point_group == 'Td'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Phosphoruspentoxide.xyz'), symmetry=True)
    assert mol.point_group == 'Td'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Tetrairidiumdodecacarbonyl.xyz'),
                      symmetry=True)
    assert mol.point_group == 'Td'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(
        os.path.join(os.path.dirname(__file__), 'data/Tetrairidiumdodecacarbonyl.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_o_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/rotated-Octamethylsilsesquioxane.xyz'),
                      symmetry=True)
    assert mol.point_group == 'O'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Dodecaethyleneoctamine.xyz'), symmetry=True)
    assert mol.point_group == 'O'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__),
                                                         'data/Dodecaethyleneoctamine.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_oh_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Sulfurhexafluoride.xyz'), symmetry=True)
    assert mol.point_group == 'Oh'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Tungstenhexacarbonyl.xyz'), symmetry=True)
    assert mol.point_group == 'Oh'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Octamethylsilsesquioxane.xyz'), symmetry=True)
    assert mol.point_group == 'Oh'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(
        os.path.join(os.path.dirname(__file__), 'data/Octamethylsilsesquioxane.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_ih_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/C60-Fullerene.xyz'), symmetry=True)
    assert mol.point_group == 'Ih'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/C60-Fullerene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_coov_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Hydrogen_Chloride.xyz'), symmetry=True)
    assert mol.point_group == 'Coov'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Fluoroacetylene.xyz'), symmetry=True)
    assert mol.point_group == 'Coov'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Fluorodiacetylene.xyz'), symmetry=True)
    assert mol.point_group == 'Coov'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Fluorodiacetylene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')


def test_dooh_point_group():
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Hydrogen.xyz'), symmetry=True)
    assert mol.point_group == 'Dooh'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Acetylene.xyz'), symmetry=True)
    assert mol.point_group == 'Dooh'
    mol = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/Diacetylene.xyz'), symmetry=True)
    assert mol.point_group == 'Dooh'
    dp.dalton_ifc.write_molecule_input(mol, dp.Basis('3-21G'), 'tmp')
    molecule, basis = dp.mol_reader('tmp.mol')
    ref_molecule, ref_basis = dp.mol_reader(os.path.join(os.path.dirname(__file__), 'data/Diacetylene.mol'))
    assert check_if_molecule_is_same(molecule.coordinates, ref_molecule.coordinates, molecule.labels,
                                     ref_molecule.labels)
    os.remove('tmp.mol')
