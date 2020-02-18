import os

import numpy as np
import pytest

import daltonproject as dp


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_tpa(datafiles):
    dalton = dp.QCProgram(program='Dalton')
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    energy = dp.Property(energy=True, two_photon_absorption=True)
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    result_1 = dalton.compute(hf, basis, water, energy)
    output = dp.PostProcess(dalton, result_1)
    assert np.allclose(-75.702096519278, output.energy)
    assert np.allclose([9.21080934, 12.0584537, 12.58553825, 13.41155621, 16.55956801], output.excitation_energies)
    assert np.allclose([1.18, 2.48, 6.39, 14.2, 14.9], output.two_photon_strengths)
    assert np.allclose([0.0732, 0.264, 0.741, 1.87, 2.99], output.two_photon_cross_sections)
    matrix_elements_S1 = np.array([[-0.0, 2.1, 0.0], [2.1, -0.0, -0.0], [0.0, -0.0, 0.0]])
    matrix_elements_S2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -3.1], [0.0, -3.1, -0.0]])
    matrix_elements_S3 = np.array([[0.0, 0.0, 4.9], [0.0, 0.0, -0.0], [4.9, -0.0, 0.0]])
    matrix_elements_S4 = np.array([[-6.9, 0.0, 0.0], [0.0, -1.1, -0.0], [0.0, -0.0, -2.3]])
    matrix_elements_S5 = np.array([[0.0, 0.0, -7.5], [0.0, 0.0, 0.0], [-7.5, 0.0, 0.0]])
    assert np.allclose(matrix_elements_S1, output.two_photon_tensor[0]) or np.allclose(
        -matrix_elements_S1, output.two_photon_tensor[0])
    assert np.allclose(matrix_elements_S2, output.two_photon_tensor[1]) or np.allclose(
        -matrix_elements_S2, output.two_photon_tensor[1])
    assert np.allclose(matrix_elements_S3, output.two_photon_tensor[2]) or np.allclose(
        -matrix_elements_S3, output.two_photon_tensor[2])
    assert np.allclose(matrix_elements_S4, output.two_photon_tensor[3]) or np.allclose(
        -matrix_elements_S4, output.two_photon_tensor[3])
    assert np.allclose(matrix_elements_S5, output.two_photon_tensor[4]) or np.allclose(
        -matrix_elements_S5, output.two_photon_tensor[4])
    excita = dp.Property(excitation_energy=True)
    result_2 = dalton.compute(hf, basis, water, excita)
    output_excita = dp.PostProcess(dalton, result_2)
    assert np.allclose(output.excitation_energies, output_excita.excitation_energies)
    os.remove(f'{result_1}.out')
    os.remove(f'{result_1}.tar.gz')
    os.remove(f'{result_2}.out')
    os.remove(f'{result_2}.tar.gz')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_lsdalton_geo_dfJ_admm(datafiles):
    lsdalton = dp.QCProgram(program='LSDalton')
    b3lyp = dp.QCMethod('DFT', 'B3LYP')
    basis = dp.Basis(basis='pcseg-0', ri='df-def2', admm='admm-1')

    # Geometry optimization
    geo = dp.Property(geometry_optimization=True)
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)
    result = lsdalton.compute(b3lyp, basis, water, geo)
    output = dp.PostProcess(lsdalton, result)
    assert np.allclose(-76.143249869196, output.energy)
    assert np.allclose(
        [
            [1.00963577e-01, -0.00000000e00, 6.40000000e-15],
            [7.08120212e-01, -0.00000000e00, 7.95314526e-01],
            [7.08120212e-01, -0.00000000e00, -7.95314526e-01],
        ],
        output.final_geometry,
    )
    water.coordinates = output.final_geometry
    os.remove(f'{result}.out')
    os.remove(f'{result}.tar.gz')

    # Excitation energies
    exci = dp.Property(excitation_energy=True)
    ex_res = lsdalton.compute(b3lyp, basis, water, exci)
    ex_out = dp.PostProcess(lsdalton, ex_res)
    assert np.allclose([6.93845695, 9.14764001, 9.18248964, 11.51374869, 13.67039309], ex_out.excitation_energies)
    assert np.allclose([0.00557589, 0.00000000, 0.08327072, 0.08157904, 0.38883407], ex_out.oscillator_strengths)
    os.remove(f'{ex_res}.out')
    os.remove(f'{ex_res}.tar.gz')


def test_hfc():
    dalton = dp.QCProgram(program='Dalton')
    dft = dp.QCMethod('DFT', 'BP86')
    mol = dp.Molecule(atoms="""\
Ti    0.000000  0.000000   0.000000
F     1.756834  0.000000   0.000000
F    -0.878417  1.521463   0.000000
F    -0.878417 -1.521463   0.000000""")
    basis = dp.Basis(basis='STO-3G')
    prop = dp.Property(energy=True, hfc_atoms=[1, 2])
    result = dalton.compute(dft, basis, mol, prop)
    output = dp.PostProcess(dalton, result)
    assert output.energy == pytest.approx(-1136.250771376731)
    assert np.allclose(output.hyperfine_coupling['total'], [15.337085, 0.312577])
    assert np.allclose(output.hyperfine_coupling['direct'], [14.941623, 0.318802])
    assert np.allclose(output.hyperfine_coupling['polarization'], [0.395462, -0.006226])


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz',
    pytest.DATADIR / 'Hydrogen.xyz',
    pytest.DATADIR / 'lspy_overlap.npy',
    pytest.DATADIR / 'lspy_kinetic.npy',
    pytest.DATADIR / 'lspy_nucel.npy',
    pytest.DATADIR / 'lspy_h1density.npy',
    pytest.DATADIR / 'lspy_coulomb.npy',
    pytest.DATADIR / 'lspy_exchange.npy',
    pytest.DATADIR / 'lspy_exchange_correlation.npy',
    pytest.DATADIR / 'lspy_fock.npy',
    pytest.DATADIR / 'lspy_eri4.npy',
    pytest.DATADIR / 'lspy_ri3.npy',
    pytest.DATADIR / 'lspy_ri2.npy',
)
def test_pylsdalton(datafiles):
    lsdalton = dp.QCProgram(program='LSDalton')
    b3lyp = dp.QCMethod('DFT', 'B3LYP')
    basis = dp.Basis(basis='pcseg-0', ri='df-def2', admm='admm-1')
    water = dp.Molecule(xyz=(datafiles / 'water.xyz'), charge=0)

    # * Dimensions
    num_atom = lsdalton.num_atoms(b3lyp, water, basis)
    num_elec = lsdalton.num_electrons(b3lyp, water, basis)
    num_basis = lsdalton.num_basis_functions(b3lyp, water, basis)
    num_ri = lsdalton.num_ri_basis_functions(b3lyp, water, basis)
    assert np.allclose(3, num_atom)
    assert np.allclose(10, num_elec)
    assert np.allclose(13, num_basis)
    assert np.allclose(113, num_ri)

    # * One-electron matrices
    #   --- code example to generate new reference data ---
    #   overlap = lsdalton.overlap_matrix(b3lyp, water, basis)
    #   np.save('/path/to/daltonproject/tests/data/lspy_overlap.npy', overlap)
    #   --- end code example to generate new reference data ---

    overlap = lsdalton.overlap_matrix(b3lyp, water, basis)
    kinetic = lsdalton.kinetic_energy_matrix(b3lyp, water, basis)
    nucel = lsdalton.nuclear_electron_attraction_matrix(b3lyp, water, basis)

    overlap_ref = np.load(str(datafiles / 'lspy_overlap.npy'))
    kinetic_ref = np.load(str(datafiles / 'lspy_kinetic.npy'))
    nucel_ref = np.load(str(datafiles / 'lspy_nucel.npy'))

    assert np.allclose(overlap_ref, overlap)
    assert np.allclose(kinetic_ref, kinetic)
    assert np.allclose(nucel_ref, nucel)

    # * Diagonalization
    # H1START constructed from the core hamiltonian MOs - i.e. by
    # diagonalization of the 1-electron matrix, and constructing the
    # AO density matrix from the occupied MOs
    density_ref = np.load(str(datafiles / 'lspy_h1density.npy'))

    one_el = kinetic + nucel
    density = lsdalton.diagonal_density(one_el, overlap, b3lyp, water, basis)

    assert np.allclose(density_ref, density)

    # * Two-electron matrices
    coulomb_ref = np.load(str(datafiles / 'lspy_coulomb.npy'))
    exchange_ref = np.load(str(datafiles / 'lspy_exchange.npy'))
    exchange_correlation_ref = np.load(str(datafiles / 'lspy_exchange_correlation.npy'))
    fock_ref = np.load(str(datafiles / 'lspy_fock.npy'))

    coulomb = lsdalton.coulomb_matrix(density, b3lyp, water, basis)
    exchange = lsdalton.exchange_matrix(density, b3lyp, water, basis)
    E, exchange_correlation = lsdalton.exchange_correlation_matrix(density, b3lyp, water, basis)
    fock = lsdalton.fock_matrix(density, b3lyp, water, basis)
    fock_ = one_el + 2.0 * coulomb - exchange + exchange_correlation

    assert np.allclose(coulomb_ref, coulomb)
    assert np.allclose(exchange_ref, exchange_ref)
    assert np.allclose(exchange_correlation_ref, exchange_correlation)
    assert np.allclose(fock_ref, fock)
    assert np.allclose(fock_ref, fock_)

    # * Integrals
    h2 = dp.Molecule(xyz=(datafiles / 'Hydrogen.xyz'), charge=0)
    b2 = dp.Basis(basis='pcseg-0', ri='pcseg-1', admm='admm-1')

    eri4_ref = np.load(str(datafiles / 'lspy_eri4.npy'))
    ri3_ref = np.load(str(datafiles / 'lspy_ri3.npy'))
    ri2_ref = np.load(str(datafiles / 'lspy_ri2.npy'))

    eri4 = lsdalton.eri4(b3lyp, h2, b2)
    ri3 = lsdalton.ri3(b3lyp, h2, b2)
    ri2 = lsdalton.ri2(b3lyp, h2, b2)

    assert np.allclose(eri4_ref, eri4)
    assert np.allclose(ri3_ref, ri3)
    assert np.allclose(ri2_ref, ri2)
