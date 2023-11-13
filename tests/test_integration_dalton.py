import textwrap

import numpy as np
import pytest

import daltonproject as dp
from daltonproject.utilities import chdir


@pytest.mark.datafiles(pytest.DATADIR / 'water.xyz', )
def test_dalton_tpa(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    energy = dp.Property(energy=True, two_photon_absorption=True)
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    with chdir(datafiles):
        settings = dp.ComputeSettings(mpi_num_procs=1, omp_num_threads=1)
        result_1 = dp.dalton.compute(molecule=water,
                                     basis=basis,
                                     qc_method=hf,
                                     properties=energy,
                                     compute_settings=settings)
    np.testing.assert_allclose(result_1.energy, -75.702096519278)
    np.testing.assert_allclose(result_1.excitation_energies,
                               [9.21080934, 12.0584537, 12.58553825, 13.41155621, 16.55956801])
    np.testing.assert_allclose(result_1.two_photon_strengths, [1.18, 2.48, 6.39, 14.2, 14.9])
    np.testing.assert_allclose(result_1.two_photon_cross_sections, [0.0732, 0.264, 0.741, 1.87, 2.99])
    elements_s1 = np.array([[-0.0, 2.1, 0.0], [2.1, -0.0, -0.0], [0.0, -0.0, 0.0]])
    elements_s2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -3.1], [0.0, -3.1, -0.0]])
    elements_s3 = np.array([[0.0, 0.0, 4.9], [0.0, 0.0, -0.0], [4.9, -0.0, 0.0]])
    elements_s4 = np.array([[-6.9, 0.0, 0.0], [0.0, -1.1, -0.0], [0.0, -0.0, -2.3]])
    elements_s5 = np.array([[0.0, 0.0, -7.5], [0.0, 0.0, 0.0], [-7.5, 0.0, 0.0]])
    assert np.allclose(result_1.two_photon_tensors[0], elements_s1) \
        or np.allclose(result_1.two_photon_tensors[0], -elements_s1)
    assert np.allclose(result_1.two_photon_tensors[1], elements_s2) \
        or np.allclose(result_1.two_photon_tensors[1], -elements_s2)
    assert np.allclose(result_1.two_photon_tensors[2], elements_s3) \
        or np.allclose(result_1.two_photon_tensors[2], -elements_s3)
    assert np.allclose(result_1.two_photon_tensors[3], elements_s4) \
        or np.allclose(result_1.two_photon_tensors[3], -elements_s4)
    assert np.allclose(result_1.two_photon_tensors[4], elements_s5) \
        or np.allclose(result_1.two_photon_tensors[4], -elements_s5)
    with pytest.raises(ValueError, match='One-photon oscillator strengths not available from TPA calculation.'):
        result_1.oscillator_strengths
    excita = dp.Property(excitation_energies=True)
    with chdir(datafiles):
        result_2 = dp.dalton.compute(molecule=water,
                                     basis=basis,
                                     qc_method=hf,
                                     properties=excita,
                                     compute_settings=settings)
    np.testing.assert_allclose(result_1.excitation_energies, result_2.excitation_energies, atol=1e-5)


@pytest.mark.datafiles(pytest.DATADIR / 'water.xyz', )
def test_dalton_dipole(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(dipole=True)
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    with chdir(datafiles):
        settings = dp.ComputeSettings(mpi_num_procs=1, omp_num_threads=1)
        result = dp.dalton.compute(molecule=water,
                                   basis=basis,
                                   qc_method=hf,
                                   properties=prop,
                                   compute_settings=settings)
    np.testing.assert_allclose(result.dipole, [1.17001531, 0., 0.])


@pytest.mark.datafiles(pytest.DATADIR / 'water.xyz', )
def test_dalton_polarizability(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(polarizabilities=True)
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    with chdir(datafiles):
        settings = dp.ComputeSettings(mpi_num_procs=1, omp_num_threads=1)
        result = dp.dalton.compute(molecule=water,
                                   basis=basis,
                                   qc_method=hf,
                                   properties=prop,
                                   compute_settings=settings)
    ref_alpha = np.array([[[5.48684006e+00, 0., 0.], [0., 1.47177553e+00, 0.], [0., 0., 4.40273540e+00]]])
    ref_freq = np.array([0.000])
    np.testing.assert_allclose(result.polarizabilities.values, ref_alpha, atol=1e-8)
    np.testing.assert_allclose(result.polarizabilities.frequencies, ref_freq, atol=1e-8)


@pytest.mark.datafiles(pytest.DATADIR / 'water.xyz', )
def test_dalton_first_hyperpolarizability(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(first_hyperpolarizability=True)
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    with chdir(datafiles):
        settings = dp.ComputeSettings(mpi_num_procs=1, omp_num_threads=1)
        result = dp.dalton.compute(molecule=water,
                                   basis=basis,
                                   qc_method=hf,
                                   properties=prop,
                                   compute_settings=settings)
    ref_beta = np.array([[[0., 0., 0.], [-0., -1.23851149, -0.], [0., -0., -18.90903982]],
                         [[0., -1.2385114, -0.], [-1.2385114, -0., 0.], [-0., 0., -0.]],
                         [[0., -0., -18.90903981], [-0., 0., -0.], [-18.90903981, -0., 0.]]])
    np.testing.assert_allclose(result.first_hyperpolarizability, ref_beta)


@pytest.mark.datafiles(pytest.DATADIR / 'water.xyz', )
def test_dalton_nmr_shieldings(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(nmr_shieldings=True)
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    with chdir(datafiles):
        settings = dp.ComputeSettings(mpi_num_procs=1, omp_num_threads=1)
        result = dp.dalton.compute(molecule=water,
                                   basis=basis,
                                   qc_method=hf,
                                   properties=prop,
                                   compute_settings=settings)
    ref_nmr_shieldings = [401.10078, 37.074151, 37.074151]
    np.testing.assert_allclose(result.nmr_shieldings, ref_nmr_shieldings)


@pytest.mark.datafiles(pytest.DATADIR / 'water.xyz', )
def test_dalton_nmr_spin_spin_couplings(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(spin_spin_couplings=True)
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    with chdir(datafiles):
        settings = dp.ComputeSettings(mpi_num_procs=1, omp_num_threads=1)
        result = dp.dalton.compute(molecule=water,
                                   basis=basis,
                                   qc_method=hf,
                                   properties=prop,
                                   compute_settings=settings)
    ref_spin_spin_couplings = [[4.8974], [-1.8712], [1.8942], [-10.9994]]
    ref_spin_spin_labels = ['H1 H1']
    np.testing.assert_allclose(result.spin_spin_couplings, ref_spin_spin_couplings)
    assert result.spin_spin_labels == ref_spin_spin_labels


def test_dalton_hfc(tmpdir):
    dft = dp.QCMethod('DFT', 'BP86')
    mol = dp.Molecule(atoms=textwrap.dedent("""Ti    0.000000  0.000000   0.000000
                                               F     1.756834  0.000000   0.000000
                                               F    -0.878417  1.521463   0.000000
                                               F    -0.878417 -1.521463   0.000000"""))
    basis = dp.Basis(basis='STO-3G')
    prop = dp.Property(energy=True, hyperfine_couplings={'atoms': [1, 2]})
    with chdir(tmpdir):
        settings = dp.ComputeSettings(mpi_num_procs=1, omp_num_threads=1)
        result = dp.dalton.compute(molecule=mol,
                                   basis=basis,
                                   qc_method=dft,
                                   properties=prop,
                                   compute_settings=settings)
    np.testing.assert_allclose(result.energy, -1136.250771376731)
    np.testing.assert_allclose(result.hyperfine_couplings.polarization, [0.395462, -0.006226], atol=1e-5)
    np.testing.assert_allclose(result.hyperfine_couplings.direct, [14.941623, 0.318802], atol=1e-5)
    np.testing.assert_allclose(result.hyperfine_couplings.total, [15.337085, 0.312577], atol=1e-5)


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz',
    pytest.DATADIR / 'Ammonia.xyz',
    pytest.DATADIR / 'Acetylene.xyz',
    pytest.DATADIR / 'ethanol.xyz',
)
def test_dalton_compute_farm(datafiles):
    hf = dp.QCMethod(qc_method='HF')
    pcseg0 = dp.Basis(basis='pcseg-0')
    energy = dp.Property(energy=True)
    molecules = []
    for molecule in ['water', 'Ammonia', 'Acetylene', 'ethanol']:
        molecules.append(dp.Molecule(input_file=(datafiles / f'{molecule}.xyz')))
    with chdir(datafiles):
        settings = dp.ComputeSettings(jobs_per_node=2)
        results = dp.dalton.compute_farm(molecules=molecules,
                                         basis=pcseg0,
                                         qc_method=hf,
                                         properties=energy,
                                         compute_settings=settings)
    ref_energies = [-75.702096519278, -56.014788641629, -76.616128280751, -153.616385456613]
    for result, ref_energy in zip(results, ref_energies):
        assert result.energy == pytest.approx(ref_energy)


@pytest.mark.datafiles(pytest.DATADIR / 'Xenontetrafluoride.xyz', )
def test_ecp_works(datafiles, tmpdir):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='def2-SVP')
    prop = dp.Property(energy=True)
    mol = dp.Molecule(input_file=(datafiles / 'Xenontetrafluoride.xyz'))
    with chdir(tmpdir):
        settings = dp.ComputeSettings(mpi_num_procs=1, omp_num_threads=1)
        result = dp.dalton.compute(molecule=mol,
                                   basis=basis,
                                   qc_method=hf,
                                   properties=prop,
                                   compute_settings=settings)
    np.testing.assert_allclose(result.energy, -725.320295554799)
    np.testing.assert_allclose(result.num_electrons, 62)
