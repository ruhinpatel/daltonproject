import os

import pytest

import daltonproject as dp


def test_get_atom_basis():
    atom_basis = dp.lsdalton_ifc.get_atom_basis(basis='STO-3G', num_atoms=3, labels=['O1', 'H1', 'H2'])
    assert atom_basis == ['STO-3G', 'STO-3G', 'STO-3G']
    atom_basis = dp.lsdalton_ifc.get_atom_basis(
        basis={'H1': 'STO-3G', 'H2': 'STO-3G', 'O1': '6-31G*'},
        num_atoms=3,
        labels=['O1', 'H1', 'H2'],
    )
    assert atom_basis == ['6-31G*', 'STO-3G', 'STO-3G']


def test_get_atom_basis_exceptions():
    with pytest.raises(KeyError, match='No basis for O1 was provided.'):
        dp.lsdalton_ifc.get_atom_basis(basis={'H1': 'STO-3G', 'H2': 'STO-3G'}, num_atoms=3, labels=['O1', 'H1', 'H2'])


def test_no_rerun():
    """Testing that a calculation will not rerun if the output file exist.
    """
    filename = '39f5b17878b109b89c7d247cf36a3d5948abe9d0'
    file = open(f'{filename}.out', 'w')
    file.write('\n@    Final HF energy:              -2.855160477243\n')
    file.close()
    file = open(f'{filename}.tar.gz', 'w')
    file.write('\n\n')
    file.close()
    with pytest.warns(UserWarning,
                      match=f'Files {filename}.out and {filename}.tar.gz already exist.' +
                      ' Not running the calculation again but will instead reuse old output files.'):
        lsdalton = dp.QCProgram(program='LSDalton')
        molecule = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/He.xyz'), charge=0)
        result = lsdalton.compute(dp.QCMethod('HF'), dp.Basis(basis='3-21G'), molecule, dp.Property(energy=True))
    output = dp.PostProcess(lsdalton, result)
    assert abs(output.energy - (-2.855160477243)) < 1e-11
    os.remove(f'{filename}.out')
    os.remove(f'{filename}.tar.gz')
