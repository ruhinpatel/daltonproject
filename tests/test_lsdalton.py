import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import daltonproject as dp

if shutil.which(cmd='lsdalton'):
    has_lsdalton = True
else:
    has_lsdalton = False


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_compute_exceptions(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='3-21G')
    energy = dp.Property(energy=True)
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    if not has_lsdalton:
        with pytest.raises(FileNotFoundError, match='lsdalton script was not found or is not executable.'):
            dp.lsdalton.compute(water, basis, hf, energy)
        with open('lsdalton', 'w') as file:
            file.write('#!/usr/bin/env bash\necho "666"')
        os.chmod('lsdalton', 0o755)
        os.environ['PATH'] += f':{os.getcwd()}'
    with pytest.raises(TypeError):
        dp.lsdalton.compute(water, basis, basis, energy)
    with pytest.raises(TypeError):
        dp.lsdalton.compute(water, hf, hf, energy)
    with pytest.raises(TypeError):
        dp.lsdalton.compute(hf, basis, hf, energy)
    with pytest.raises(TypeError):
        dp.lsdalton.compute(water, basis, hf, hf)
    if not has_lsdalton:
        os.remove('lsdalton')


@pytest.mark.datafiles(
    pytest.DATADIR / 'input_He.out', )
def test_filename_warning_one(datafiles):
    with pytest.warns(UserWarning, match='.tar.gz not found, some functionality will not be available.'):
        dp.lsdalton.OutputParser(datafiles / 'input_He')


@pytest.mark.datafiles(
    pytest.DATADIR / 'input_He.tar.gz', )
def test_filename_warning_two(datafiles):
    with pytest.warns(UserWarning, match='.out not found, some functionality will not be available.'):
        dp.lsdalton.OutputParser(datafiles / 'input_He')


@pytest.mark.filterwarnings('ignore::UserWarning')
def test_filename_exception():
    with pytest.raises(FileNotFoundError, match='Neither test.out nor test.tar.gz was found.'):
        dp.lsdalton.OutputParser('test')


@pytest.mark.datafiles(
    pytest.DATADIR / 'lsdalton_energy.out', )
@pytest.mark.filterwarnings('ignore::UserWarning')
def test_energy(datafiles):
    output = dp.lsdalton.OutputParser(datafiles / 'lsdalton_energy')
    reference = -76.072266941265
    assert abs(output.energy - reference) < 1e-11


@pytest.mark.datafiles(
    pytest.DATADIR / 'empty_file.out', )
@pytest.mark.filterwarnings('ignore::UserWarning')
def test_energy_exceptions(datafiles):
    filename = (datafiles / 'empty_file')
    output = dp.lsdalton.OutputParser(filename)
    with pytest.raises(Exception, match=f'Energy not found in {filename}.'):
        output.energy


@pytest.mark.datafiles(
    pytest.DATADIR / 'lsdalton_energy.out', )
@pytest.mark.filterwarnings('ignore::UserWarning')
def test_electronic_energy(datafiles):
    output = dp.lsdalton.OutputParser(datafiles / 'lsdalton_energy')
    reference = -85.891743402431
    assert abs(output.electronic_energy - reference) < 1e-11


@pytest.mark.datafiles(
    pytest.DATADIR / 'empty_file.out', )
@pytest.mark.filterwarnings('ignore::UserWarning')
def test_electronic_energy_exceptions(datafiles):
    filename = (datafiles / 'empty_file')
    output = dp.lsdalton.OutputParser(filename)
    with pytest.raises(Exception, match=f'Electronic energy not found in {filename}.'):
        output.electronic_energy


@pytest.mark.datafiles(
    pytest.DATADIR / 'lsdalton_energy.out', )
@pytest.mark.filterwarnings('ignore::UserWarning')
def test_nuclear_repulsion_energy(datafiles):
    output = dp.lsdalton.OutputParser(datafiles / 'lsdalton_energy')
    reference = 9.819476461165
    assert abs(output.nuclear_repulsion_energy - reference) < 1e-11


@pytest.mark.datafiles(
    pytest.DATADIR / 'empty_file.out', )
@pytest.mark.filterwarnings('ignore::UserWarning')
def test_nuclear_repulsion_energy_exceptions(datafiles):
    filename = (datafiles / 'empty_file')
    output = dp.lsdalton.OutputParser(filename)
    with pytest.raises(Exception, match=f'Nuclear repulsion energy not found in {filename}.'):
        output.nuclear_repulsion_energy


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_set_lsdalton_state(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='3-21G')
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    dp.lsdalton.integrals.pyls = True
    with pytest.raises(TypeError):
        dp.lsdalton.integrals._set_lsdalton_state(basis, basis, hf)
    with pytest.raises(TypeError):
        dp.lsdalton.integrals._set_lsdalton_state(water, water, hf)
    with pytest.raises(TypeError):
        dp.lsdalton.integrals._set_lsdalton_state(water, basis, basis)
    dp.lsdalton.integrals.pyls = None


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_pylsdalton_exceptions(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='3-21G')
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    density = np.zeros(shape=(2, 2))
    hamiltonian = np.zeros(shape=(2, 2))
    metric = np.zeros(shape=(2, 2))
    specs = 'CRRRR'
    dp.lsdalton.integrals.pyls = None
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.num_atoms(water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.num_electrons(water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.num_basis_functions(water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.num_ri_basis_functions(water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.overlap_matrix(water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.kinetic_energy_matrix(water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.nuclear_electron_attraction_matrix(water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.coulomb_matrix(density, water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.exchange_matrix(density, water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.exchange_correlation_matrix(density, water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.fock_matrix(density, water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.eri(specs, water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.eri4(water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.ri3(water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.ri2(water, basis, hf)
    with pytest.raises(Exception, match='PyLSDalton is not available.'):
        dp.lsdalton.diagonal_density(hamiltonian, metric, water, basis, hf)


@pytest.mark.datafiles(
    pytest.DATADIR / 'He.xyz', )
def test_no_rerun(datafiles):
    """Testing that a calculation will not rerun if the output file exist."""
    filename = '60dbaf163ffc67b55392e46b3bf8daeafed82838'
    with Path(f'{filename}.out').open('w') as f:
        f.write('\n@    Final HF energy:              -2.855160477243\n')
    with Path(f'{filename}.tar.gz').open('w') as f:
        f.write('\n\n')
    if not has_lsdalton:
        with open('lsdalton', 'w') as file:
            file.write('#!/usr/bin/env bash\necho "666"')
        os.chmod('lsdalton', 0o755)
        os.environ['PATH'] += f':{os.getcwd()}'
    with pytest.warns(UserWarning, match='output files already exist and will be reused.'):
        output = dp.lsdalton.compute(dp.Molecule(xyz=(datafiles / 'He.xyz')), dp.Basis(basis='3-21G'),
                                     dp.QCMethod('HF'), dp.Property(energy=True))
    assert output.energy == pytest.approx(-2.855160477243)
    os.remove(f'{filename}.out')
    os.remove(f'{filename}.tar.gz')
    if not has_lsdalton:
        os.remove('lsdalton')


def test_lsdalton_input():
    """Testing what will be written to the dal file."""
    hf = dp.QCMethod('HF')
    prop = dp.Property(dipole_gradient=True)
    ref_lsdalton_input = ('**GENERAL\n' + '.NOGCBASIS\n' + '.TIME\n' + '**WAVE FUNCTION\n' + '.HF\n' + '*DENSOPT\n'
                          + '.VanLenthe\n' + '**INTEGRALS\n' + '.NOFAMILY\n' + '**OPENRSP\n'
                          + '*RESPONSE FUNCTION\n' + '$PROPERTY\n' + '.PERTURBATION\n' + '2\n' + 'GEO\n' + 'GEO\n'
                          + '.KN-RULE\n' + '0\n' + '$PROPERTY\n' + '.PERTURBATION\n' + '2\n' + 'GEO\n' + 'EL\n'
                          + '.KN-RULE\n' + '0\n' + '*END OF INPUT\n')
    lsdalton_input = dp.lsdalton.program.lsdalton_input(hf, prop)
    assert ref_lsdalton_input == lsdalton_input
    prop = dp.Property()
    prop.polarizability_gradient(frequencies=[0.0, 0.1])
    ref_lsdalton_input = ('**GENERAL\n' + '.NOGCBASIS\n' + '.TIME\n' + '**WAVE FUNCTION\n' + '.HF\n' + '*DENSOPT\n'
                          + '.VanLenthe\n' + '**INTEGRALS\n' + '.NOFAMILY\n' + '**OPENRSP\n'
                          + '*RESPONSE FUNCTION\n' + '$PROPERTY\n' + '.PERTURBATION\n' + '2\n' + 'GEO\n' + 'GEO\n'
                          + '.KN-RULE\n' + '0\n' + '$PROPERTY\n' + '.PERTURBATION\n' + '3\n' + 'GEO\n' + 'EL\n'
                          + 'EL\n' + '.FREQUENCY\n' + '2\n' + '0.0\n' + '0.1\n' + '.KN-RULE\n' + '0\n'
                          '*END OF INPUT\n')
    lsdalton_input = dp.lsdalton.program.lsdalton_input(hf, prop)
    assert ref_lsdalton_input == lsdalton_input
