import os
import textwrap

import numpy as np
import pytest

import daltonproject as dp


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_dalton_tpa(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    energy = dp.Property(energy=True, two_photon_absorption=True)
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    result_1 = dp.dalton.compute(water, basis, hf, energy)
    assert np.allclose(-75.702096519278, result_1.energy)
    assert np.allclose([9.21080934, 12.0584537, 12.58553825, 13.41155621, 16.55956801],
                       result_1.excitation_energies)
    assert np.allclose([1.18, 2.48, 6.39, 14.2, 14.9], result_1.two_photon_strengths)
    assert np.allclose([0.0732, 0.264, 0.741, 1.87, 2.99], result_1.two_photon_cross_sections)
    elements_s1 = np.array([[-0.0, 2.1, 0.0], [2.1, -0.0, -0.0], [0.0, -0.0, 0.0]])
    elements_s2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -3.1], [0.0, -3.1, -0.0]])
    elements_s3 = np.array([[0.0, 0.0, 4.9], [0.0, 0.0, -0.0], [4.9, -0.0, 0.0]])
    elements_s4 = np.array([[-6.9, 0.0, 0.0], [0.0, -1.1, -0.0], [0.0, -0.0, -2.3]])
    elements_s5 = np.array([[0.0, 0.0, -7.5], [0.0, 0.0, 0.0], [-7.5, 0.0, 0.0]])
    assert np.allclose(elements_s1, result_1.two_photon_tensors[0]) or np.allclose(
        -elements_s1, result_1.two_photon_tensors[0])
    assert np.allclose(elements_s2, result_1.two_photon_tensors[1]) or np.allclose(
        -elements_s2, result_1.two_photon_tensors[1])
    assert np.allclose(elements_s3, result_1.two_photon_tensors[2]) or np.allclose(
        -elements_s3, result_1.two_photon_tensors[2])
    assert np.allclose(elements_s4, result_1.two_photon_tensors[3]) or np.allclose(
        -elements_s4, result_1.two_photon_tensors[3])
    assert np.allclose(elements_s5, result_1.two_photon_tensors[4]) or np.allclose(
        -elements_s5, result_1.two_photon_tensors[4])
    with pytest.raises(ValueError, match='One-photon oscillator strengths not available from TPA calculation.'):
        result_1.oscillator_strengths
    excita = dp.Property(excitation_energy=True)
    result_2 = dp.dalton.compute(water, basis, hf, excita)
    assert np.allclose(result_1.excitation_energies, result_2.excitation_energies)
    os.remove(f'{result_1.filename}.dal')
    os.remove(f'{result_1.filename}.mol')
    os.remove(f'{result_1.filename}.out')
    os.remove(f'{result_1.filename}.tar.gz')
    os.remove(f'{result_2.filename}.dal')
    os.remove(f'{result_2.filename}.mol')
    os.remove(f'{result_2.filename}.out')
    os.remove(f'{result_2.filename}.tar.gz')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_dalton_dipole(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(dipole=True)
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    result = dp.dalton.compute(water, basis, hf, prop)
    assert np.allclose([1.17001531, 0., 0.], result.dipole)


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_dalton_polarizability(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(polarizability=True)
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    result = dp.dalton.compute(water, basis, hf, prop)
    ref_alpha = np.array([[5.48684006e+00, 0., 0.], [0., 1.47177553e+00, 0.], [0., 0., 4.40273540e+00]])
    assert np.allclose(ref_alpha, result.polarizability)


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_dalton_first_hyperpolarizability(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(first_hyperpolarizability=True)
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    result = dp.dalton.compute(water, basis, hf, prop)
    ref_beta = np.array([[[0., 0., 0.], [-0., -1.23851149, -0.], [0., -0., -18.90903982]],
                         [[0., -1.2385114, -0.], [-1.2385114, -0., 0.], [-0., 0., -0.]],
                         [[0., -0., -18.90903981], [-0., 0., -0.], [-18.90903981, -0., 0.]]])

    assert np.allclose(ref_beta, result.first_hyperpolarizability)


def test_dalton_hfc():
    dft = dp.QCMethod('DFT', 'BP86')
    mol = dp.Molecule(atoms=textwrap.dedent("""Ti    0.000000  0.000000   0.000000
                                               F     1.756834  0.000000   0.000000
                                               F    -0.878417  1.521463   0.000000
                                               F    -0.878417 -1.521463   0.000000"""))
    basis = dp.Basis(basis='STO-3G')
    prop = dp.Property(energy=True, hyperfine_coupling=[1, 2])
    result = dp.dalton.compute(mol, basis, dft, prop)
    assert result.energy == pytest.approx(-1136.250771376731)
    print(result.hyperfine_couplings)
    assert np.allclose(result.hyperfine_couplings[0], [0.395462, -0.006226])
    assert np.allclose(result.hyperfine_couplings[1], [14.941623, 0.318802])
    assert np.allclose(result.hyperfine_couplings[2], [15.337085, 0.312577])
    os.remove(f'{result.filename}.dal')
    os.remove(f'{result.filename}.mol')
    os.remove(f'{result.filename}.out')
    os.remove(f'{result.filename}.tar.gz')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_lsdalton_program(datafiles):
    b3lyp = dp.QCMethod('DFT', 'B3LYP')
    basis = dp.Basis(basis='pcseg-0', ri='df-def2', admm='admm-1')
    # Geometry optimization
    geo = dp.Property(geometry_optimization=True)
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    result = dp.lsdalton.compute(water, basis, b3lyp, geo)
    assert np.allclose(-76.143249869196, result.energy)
    assert np.allclose(
        [
            [1.00963577e-01, -0.00000000e00, 6.40000000e-15],
            [7.08120212e-01, -0.00000000e00, 7.95314526e-01],
            [7.08120212e-01, -0.00000000e00, -7.95314526e-01],
        ],
        result.final_geometry,
    )
    water.coordinates = result.final_geometry
    os.remove(f'{result.filename}.dal')
    os.remove(f'{result.filename}.mol')
    os.remove(f'{result.filename}.out')
    os.remove(f'{result.filename}.molecule_out.xyz')
    os.remove(f'{result.filename}.tar.gz')
    # Excitation energies
    exci = dp.Property(excitation_energy=True)
    result = dp.lsdalton.compute(water, basis, b3lyp, exci)
    assert np.allclose([6.93845695, 9.14764001, 9.18248964, 11.51374869, 13.67039309], result.excitation_energies)
    assert np.allclose([0.00557589, 0.00000000, 0.08327072, 0.08157904, 0.38883407], result.oscillator_strengths)
    os.remove(f'{result.filename}.dal')
    os.remove(f'{result.filename}.mol')
    os.remove(f'{result.filename}.out')
    os.remove(f'{result.filename}.tar.gz')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_pylsdalton_dimensions(datafiles):
    """Dimensions."""
    b3lyp = dp.QCMethod('DFT', 'B3LYP')
    basis = dp.Basis(basis='pcseg-0', ri='df-def2', admm='admm-1')
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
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
    basis = dp.Basis(basis='pcseg-0', ri='df-def2', admm='admm-1')
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    overlap = dp.lsdalton.overlap_matrix(water, basis, b3lyp)
    kinetic = dp.lsdalton.kinetic_energy_matrix(water, basis, b3lyp)
    nucel = dp.lsdalton.nuclear_electron_attraction_matrix(water, basis, b3lyp)
    overlap_ref = np.load(str(datafiles / 'lspy_overlap.npy'))
    kinetic_ref = np.load(str(datafiles / 'lspy_kinetic.npy'))
    nucel_ref = np.load(str(datafiles / 'lspy_nucel.npy'))
    assert np.allclose(overlap_ref, overlap)
    assert np.allclose(kinetic_ref, kinetic)
    assert np.allclose(nucel_ref, nucel)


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
    basis = dp.Basis(basis='pcseg-0', ri='df-def2', admm='admm-1')
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    density_ref = np.load(str(datafiles / 'lspy_h1density.npy'))
    overlap = np.load(str(datafiles / 'lspy_overlap.npy'))
    kinetic = np.load(str(datafiles / 'lspy_kinetic.npy'))
    nucel = np.load(str(datafiles / 'lspy_nucel.npy'))
    one_el = kinetic + nucel
    density = dp.lsdalton.diagonal_density(one_el, overlap, water, basis, b3lyp)
    assert np.allclose(density_ref, density)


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
    basis = dp.Basis(basis='pcseg-0', ri='df-def2', admm='admm-1')
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    coulomb_ref = np.load(str(datafiles / 'lspy_coulomb.npy'))
    exchange_ref = np.load(str(datafiles / 'lspy_exchange.npy'))
    exchange_correlation_ref = np.load(str(datafiles / 'lspy_exchange_correlation.npy'))
    fock_ref = np.load(str(datafiles / 'lspy_fock.npy'))
    density = np.load(str(datafiles / 'lspy_h1density.npy'))
    kinetic = np.load(str(datafiles / 'lspy_kinetic.npy'))
    nucel = np.load(str(datafiles / 'lspy_nucel.npy'))
    one_el = kinetic + nucel
    coulomb = dp.lsdalton.coulomb_matrix(density, water, basis, b3lyp)
    exchange = dp.lsdalton.exchange_matrix(density, water, basis, b3lyp)
    xc_energy, xc_matrix = dp.lsdalton.exchange_correlation_matrix(density, water, basis, b3lyp)
    fock = dp.lsdalton.fock_matrix(density, water, basis, b3lyp)
    fock_alt = one_el + 2.0*coulomb - exchange + xc_matrix
    assert np.allclose(coulomb_ref, coulomb)
    assert np.allclose(exchange_ref, exchange_ref)
    assert np.allclose(exchange_correlation_ref, xc_matrix)
    assert np.allclose(fock_ref, fock)
    assert np.allclose(fock_ref, fock_alt)
    os.remove('DALTON.QUAD00000000131')


@pytest.mark.datafiles(
    pytest.DATADIR / 'Hydrogen.xyz',
    pytest.DATADIR / 'lspy_eri4.npy',
    pytest.DATADIR / 'lspy_ri3.npy',
    pytest.DATADIR / 'lspy_ri2.npy',
)
def test_pylsdalton_integrals(datafiles):
    """Integrals."""
    b3lyp = dp.QCMethod('DFT', 'B3LYP')
    h2 = dp.Molecule(xyz=(datafiles / 'Hydrogen.xyz'), charge=0)
    b2 = dp.Basis(basis='pcseg-0', ri='pcseg-1', admm='admm-1')
    eri4_ref = np.load(str(datafiles / 'lspy_eri4.npy'))
    ri3_ref = np.load(str(datafiles / 'lspy_ri3.npy'))
    ri2_ref = np.load(str(datafiles / 'lspy_ri2.npy'))
    eri4 = dp.lsdalton.eri4(h2, b2, b3lyp)
    ri3 = dp.lsdalton.ri3(h2, b2, b3lyp)
    ri2 = dp.lsdalton.ri2(h2, b2, b3lyp)
    assert np.allclose(eri4_ref, eri4)
    assert np.allclose(ri3_ref, ri3)
    assert np.allclose(ri2_ref, ri2)
    os.remove('LSDALTON.OUT')
    os.remove('LSDALTON.ERR')
