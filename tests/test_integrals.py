import os

import numpy as np
import pytest

import daltonproject as dp


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_pylsdalton_dimensions(datafiles):
    """Dimensions."""
    b3lyp = dp.QCMethod('DFT', 'B3LYP')
    basis = dp.Basis(basis='pcseg-0', ri='def2-universal-JKFIT', admm='admm-1')
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    num_atom = dp.lsdalton.num_atoms(water, basis, b3lyp)
    num_electrons = dp.lsdalton.num_electrons(water, basis, b3lyp)
    num_basis = dp.lsdalton.num_basis_functions(water, basis, b3lyp)
    num_ri = dp.lsdalton.num_ri_basis_functions(water, basis, b3lyp)
    assert num_atom == 3
    assert num_electrons == 10
    assert num_basis == 13
    assert num_ri == 113
    os.remove('LSDALTON.OUT')
    os.remove('LSDALTON.ERR')
    os.remove('de29e0bb20ed1229aba86cdfb3f52472da163324.mol')
    os.remove('de29e0bb20ed1229aba86cdfb3f52472da163324.dal')
    os.remove('pcseg-0')
    os.remove('def2-universal-JKFIT')
    os.remove('admm-1')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz',
    pytest.DATADIR / 'lspy_overlap.npy',
    pytest.DATADIR / 'lspy_kinetic.npy',
    pytest.DATADIR / 'lspy_nucel.npy',
)
def test_pylsdalton_1el(datafiles):
    """One-electron matrices.

    --- code example to generate new reference data ---
    overlap = dp.lsdalton.overlap_matrix(water, basis, b3lyp)
    np.save('/path/to/daltonproject/tests/data/lspy_overlap.npy', overlap)
    --- end code example to generate new reference data ---
    """
    b3lyp = dp.QCMethod('DFT', 'B3LYP')
    basis = dp.Basis(basis='pcseg-0', ri='def2-universal-JKFIT', admm='admm-1')
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    overlap = dp.lsdalton.overlap_matrix(water, basis, b3lyp)
    kinetic = dp.lsdalton.kinetic_energy_matrix(water, basis, b3lyp)
    nucel = dp.lsdalton.nuclear_electron_attraction_matrix(water, basis, b3lyp)
    ref_overlap = np.load(f'{datafiles}/lspy_overlap.npy')
    ref_kinetic = np.load(f'{datafiles}/lspy_kinetic.npy')
    ref_nucel = np.load(f'{datafiles}/lspy_nucel.npy')
    np.testing.assert_allclose(overlap, ref_overlap)
    np.testing.assert_allclose(kinetic, ref_kinetic)
    np.testing.assert_allclose(nucel, ref_nucel)
    os.remove('pcseg-0')
    os.remove('def2-universal-JKFIT')
    os.remove('admm-1')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz',
    pytest.DATADIR / 'lspy_overlap.npy',
    pytest.DATADIR / 'lspy_h1density.npy',
    pytest.DATADIR / 'lspy_kinetic.npy',
    pytest.DATADIR / 'lspy_nucel.npy',
)
def test_pylsdalton_diag(datafiles):
    """Diagonalization.

    H1START constructed from the core hamiltonian MOs - i.e. by
    diagonalization of the 1-electron matrix, and constructing the
    AO density matrix from the occupied MOs.
    """
    b3lyp = dp.QCMethod('DFT', 'B3LYP')
    basis = dp.Basis(basis='pcseg-0', ri='def2-universal-JKFIT', admm='admm-1')
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    density_ref = np.load(f'{datafiles}/lspy_h1density.npy')
    overlap = np.load(f'{datafiles}/lspy_overlap.npy')
    kinetic = np.load(f'{datafiles}/lspy_kinetic.npy')
    nucel = np.load(f'{datafiles}/lspy_nucel.npy')
    one_el = kinetic + nucel
    density = dp.lsdalton.diagonal_density(one_el, overlap, water, basis, b3lyp)
    np.testing.assert_allclose(density, density_ref, atol=1e-12)
    os.remove('pcseg-0')
    os.remove('def2-universal-JKFIT')
    os.remove('admm-1')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz',
    pytest.DATADIR / 'lspy_h1density.npy',
    pytest.DATADIR / 'lspy_kinetic.npy',
    pytest.DATADIR / 'lspy_nucel.npy',
    pytest.DATADIR / 'lspy_coulomb.npy',
    pytest.DATADIR / 'lspy_exchange.npy',
    pytest.DATADIR / 'lspy_exchange_correlation.npy',
    pytest.DATADIR / 'lspy_fock.npy',
)
def test_pylsdalton_2el(datafiles):
    """Two-electron matrices."""
    b3lyp = dp.QCMethod('DFT', 'B3LYP')
    basis = dp.Basis(basis='pcseg-0', ri='def2-universal-JKFIT', admm='admm-1')
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    ref_coulomb = np.load(f'{datafiles}/lspy_coulomb.npy')
    ref_exchange = np.load(f'{datafiles}/lspy_exchange.npy')
    ref_exchange_correlation = np.load(f'{datafiles}/lspy_exchange_correlation.npy')
    ref_fock = np.load(f'{datafiles}/lspy_fock.npy')
    density = np.load(f'{datafiles}/lspy_h1density.npy')
    kinetic = np.load(f'{datafiles}/lspy_kinetic.npy')
    nucel = np.load(f'{datafiles}/lspy_nucel.npy')
    one_el = kinetic + nucel
    coulomb = dp.lsdalton.coulomb_matrix(density, water, basis, b3lyp)
    exchange = dp.lsdalton.exchange_matrix(density, water, basis, b3lyp)
    xc_energy, xc_matrix = dp.lsdalton.exchange_correlation(density, water, basis, b3lyp)
    fock = dp.lsdalton.fock_matrix(density, water, basis, b3lyp)
    alt_fock = one_el + 2.0*coulomb - exchange + xc_matrix
    np.testing.assert_allclose(coulomb, ref_coulomb, atol=1e-12)
    np.testing.assert_allclose(exchange, -ref_exchange, atol=1e-12)
    np.testing.assert_allclose(xc_matrix, ref_exchange_correlation, atol=1e-12)
    np.testing.assert_allclose(fock, ref_fock, atol=1e-12)
    np.testing.assert_allclose(alt_fock, ref_fock, atol=1e-12)
    os.remove('DALTON.QUAD00000000131')
    os.remove('pcseg-0')
    os.remove('def2-universal-JKFIT')
    os.remove('admm-1')
    os.remove('XC_GRID_FORMATTED')


@pytest.mark.datafiles(
    pytest.DATADIR / 'Hydrogen.xyz',
    pytest.DATADIR / 'lspy_eri4.npy',
    pytest.DATADIR / 'lspy_ri3.npy',
    pytest.DATADIR / 'lspy_ri2.npy',
)
def test_pylsdalton_ri(datafiles):
    """(E)RI Integrals."""
    b3lyp = dp.QCMethod('DFT', 'B3LYP')
    h2 = dp.Molecule(input_file=(datafiles / 'Hydrogen.xyz'))
    b2 = dp.Basis(basis='pcseg-0', ri='pcseg-1', admm='admm-1')
    ref_eri4 = np.load(f'{datafiles}/lspy_eri4.npy')
    ref_ri3 = np.load(f'{datafiles}/lspy_ri3.npy')
    ref_ri2 = np.load(f'{datafiles}/lspy_ri2.npy')
    eri4 = dp.lsdalton.eri4(h2, b2, b3lyp)
    ri3 = dp.lsdalton.ri3(h2, b2, b3lyp)
    ri2 = dp.lsdalton.ri2(h2, b2, b3lyp)
    np.testing.assert_allclose(eri4, ref_eri4)
    np.testing.assert_allclose(ri3, ref_ri3)
    np.testing.assert_allclose(ri2, ref_ri2)
    os.remove('LSDALTON.OUT')
    os.remove('LSDALTON.ERR')
    os.remove('4f3b8e3347ec7df4e53922851b9300f8ca867b6e.mol')
    os.remove('4f3b8e3347ec7df4e53922851b9300f8ca867b6e.dal')
    os.remove('pcseg-0')
    os.remove('pcseg-1')
    os.remove('admm-1')
