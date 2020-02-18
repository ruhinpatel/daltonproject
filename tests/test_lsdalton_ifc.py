import os
from pathlib import Path

import numpy as np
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


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_lsdalton_ifc_exceptions(datafiles):
    lsdalton = dp.QCProgram(program='LSDalton')
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='3-21G')
    energy = dp.Property(energy=True)
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    with pytest.raises(TypeError):
        lsdalton.compute(basis, basis, water, energy)
    with pytest.raises(TypeError):
        lsdalton.compute(hf, hf, water, energy)
    with pytest.raises(TypeError):
        lsdalton.compute(hf, basis, hf, energy)
    with pytest.raises(TypeError):
        lsdalton.compute(hf, basis, water, hf)


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_get_filename_exceptions(datafiles):
    lsdalton = dp.QCProgram(program='LSDalton')
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='3-21G')
    energy = dp.Property(energy=True)
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    with pytest.raises(TypeError):
        lsdalton.get_filename(basis, basis, water, energy)
    with pytest.raises(TypeError):
        lsdalton.get_filename(hf, hf, water, energy)
    with pytest.raises(TypeError):
        lsdalton.get_filename(hf, basis, hf, energy)
    with pytest.raises(TypeError):
        lsdalton.get_filename(hf, basis, water, hf)


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_set_lsdalton_state(datafiles):
    lsdalton = dp.QCProgram(program='LSDalton')
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='3-21G')
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    with pytest.raises(TypeError):
        lsdalton.set_lsdalton_state(basis, basis, water)
    with pytest.raises(TypeError):
        lsdalton.compute(hf, hf, water)
    with pytest.raises(TypeError):
        lsdalton.compute(hf, basis, hf)


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_pylsdalton_exceptions(datafiles):
    lsdalton = dp.QCProgram(program='LSDalton')
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='3-21G')
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    density = np.zeros(shape=(2, 2))
    specs = 'CRRRR'
    has_pylsdalton_save = lsdalton._has_pylsdalton
    lsdalton._has_pylsdalton = False
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.num_atoms(hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.num_electrons(hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.num_basis_functions(hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.num_ri_basis_functions(hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.overlap_matrix(hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.kinetic_energy_matrix(hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.nuclear_electron_attraction_matrix(hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.coulomb_matrix(density, hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.exchange_matrix(density, hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.exchange_correlation_matrix(density, hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.fock_matrix(density, hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.eri(specs, hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.eri4(hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.ri3(hf, water, basis)
    with pytest.raises(Exception, match='PyLSDalton not available.'):
        lsdalton.ri2(hf, water, basis)
    lsdalton._has_pylsdalton = has_pylsdalton_save


@pytest.mark.datafiles(
    pytest.DATADIR / 'He.xyz', )
def test_no_rerun(datafiles):
    """Testing that a calculation will not rerun if the output file exist.
    """
    filename = '1b4ba3e164c55563bf1becae428bb3cfc8c7f1c1'
    with Path(f'{filename}.out').open('w') as f:
        f.write('\n@    Final HF energy:              -2.855160477243\n')

    with Path(f'{filename}.tar.gz').open('w') as f:
        f.write('\n\n')

    with pytest.warns(UserWarning,
                      match=f'Files {filename}.out and {filename}.tar.gz already exist.' +
                      ' Not running the calculation again but will instead reuse old output files.'):
        lsdalton = dp.QCProgram(program='LSDalton')
        molecule = dp.Molecule(xyz=(datafiles / 'He.xyz'), charge=0)
        result = lsdalton.compute(dp.QCMethod('HF'), dp.Basis(basis='3-21G'), molecule, dp.Property(energy=True))
    output = dp.PostProcess(lsdalton, result)
    assert output.energy == pytest.approx(-2.855160477243)
    os.remove(f'{filename}.out')
    os.remove(f'{filename}.tar.gz')


def test_lsdalton_input():
    """Testing what will be written to the dal file
    """
    hf = dp.QCMethod('HF')
    prop = dp.Property(dipole_gradient=True)

    ref_lsdalton_input = ('**GENERAL\n' + '.NOGCBASIS\n' + '.TIME\n' + '**WAVE FUNCTION\n' + '.HF\n' + '*DENSOPT\n' +
                          '.VanLenthe\n' + '**INTEGRALS\n' + '.NOFAMILY\n' + '**OPENRSP\n' + '*RESPONSE FUNCTION\n' +
                          '$PROPERTY\n' + '.PERTURBATION\n' + '2\n' + 'GEO\n' + 'GEO\n' + '.KN-RULE\n' + '0\n' +
                          '$PROPERTY\n' + '.PERTURBATION\n' + '2\n' + 'GEO\n' + 'EL\n' + '.KN-RULE\n' + '0\n' +
                          '*END OF INPUT\n')

    lsdalton_input = dp.lsdalton_ifc.lsdalton_input(hf, prop)

    assert ref_lsdalton_input == lsdalton_input
    prop = dp.Property()
    prop.polarizability_gradient(frequencies=[0.0, 0.1])

    ref_lsdalton_input = ('**GENERAL\n' + '.NOGCBASIS\n' + '.TIME\n' + '**WAVE FUNCTION\n' + '.HF\n' + '*DENSOPT\n' +
                          '.VanLenthe\n' + '**INTEGRALS\n' + '.NOFAMILY\n' + '**OPENRSP\n' + '*RESPONSE FUNCTION\n' +
                          '$PROPERTY\n' + '.PERTURBATION\n' + '2\n' + 'GEO\n' + 'GEO\n' + '.KN-RULE\n' + '0\n' +
                          '$PROPERTY\n' + '.PERTURBATION\n' + '3\n' + 'GEO\n' + 'EL\n' + 'EL\n' + '.FREQUENCY\n' +
                          '2\n' + '0.0\n' + '0.1\n' + '.KN-RULE\n' + '0\n'
                          '*END OF INPUT\n')

    lsdalton_input = dp.lsdalton_ifc.lsdalton_input(hf, prop)

    assert ref_lsdalton_input == lsdalton_input
