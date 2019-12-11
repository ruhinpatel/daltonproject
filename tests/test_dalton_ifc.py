import os

import pytest

import daltonproject as dp


def test_get_atom_basis():
    atom_basis = dp.dalton_ifc.get_atom_basis(basis='STO-3G', num_atoms=3, labels=['O1', 'H1', 'H2'])
    assert atom_basis == ['STO-3G', 'STO-3G', 'STO-3G']
    atom_basis = dp.dalton_ifc.get_atom_basis(
        basis={'H1': 'STO-3G', 'H2': 'STO-3G', 'O1': '6-31G*'},
        num_atoms=3,
        labels=['O1', 'H1', 'H2'],
    )
    assert atom_basis == ['6-31G*', 'STO-3G', 'STO-3G']


def test_get_atom_basis_exceptions():
    with pytest.raises(KeyError):
        dp.dalton_ifc.get_atom_basis(basis={'H1': 'STO-3G', 'H2': 'STO-3G'}, num_atoms=3, labels=['O1', 'H1', 'H2'])


def test_no_rerun():
    """Testing that a calculation will not rerun if the output file exist.
    """
    file = open('5c05dc2788cae9141e36d2e25267ccb8c28ae5bc.out', 'w')
    file.write('\n@    Final HF energy:              -2.855160477243\n')
    file.close()
    file = open('5c05dc2788cae9141e36d2e25267ccb8c28ae5bc.tar.gz', 'w')
    file.write('\n\n')
    file.close()
    with pytest.warns(UserWarning):
        dalton = dp.QCProgram(program='Dalton')
        molecule = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/He.xyz'), charge=0)
        result = dalton.compute(dp.QCMethod('HF'), dp.Basis(basis='3-21G'), molecule, dp.Property(energy=True))
    output = dp.PostProcess(dalton, result)
    assert abs(output.energy - (-2.855160477243)) < 10**-11
    os.remove('5c05dc2788cae9141e36d2e25267ccb8c28ae5bc.out')
    os.remove('5c05dc2788cae9141e36d2e25267ccb8c28ae5bc.tar.gz')
