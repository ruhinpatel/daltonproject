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
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    result_1 = dp.dalton.compute(water, basis, hf, energy)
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
    result_2 = dp.dalton.compute(water, basis, hf, excita)
    np.testing.assert_allclose(result_1.excitation_energies, result_2.excitation_energies, atol=1e-5)
    os.remove(f'{result_1.filename}.dal')
    os.remove(f'{result_1.filename}.mol')
    os.remove(f'{result_1.filename}.out')
    os.remove(f'{result_1.filename}.tar.gz')
    os.remove(f'{result_2.filename}.dal')
    os.remove(f'{result_2.filename}.mol')
    os.remove(f'{result_2.filename}.out')
    os.remove(f'{result_2.filename}.tar.gz')
    os.remove('pcseg-0')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_dalton_dipole(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(dipole=True)
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    result = dp.dalton.compute(water, basis, hf, prop)
    np.testing.assert_allclose(result.dipole, [1.17001531, 0., 0.])
    os.remove(f'{result.filename}.dal')
    os.remove(f'{result.filename}.mol')
    os.remove(f'{result.filename}.out')
    os.remove(f'{result.filename}.tar.gz')
    os.remove('pcseg-0')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_dalton_polarizability(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(polarizability=True)
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    result = dp.dalton.compute(water, basis, hf, prop)
    ref_alpha = np.array([[5.48684006e+00, 0., 0.], [0., 1.47177553e+00, 0.], [0., 0., 4.40273540e+00]])
    np.testing.assert_allclose(result.polarizability, ref_alpha, atol=1e-8)
    os.remove(f'{result.filename}.dal')
    os.remove(f'{result.filename}.mol')
    os.remove(f'{result.filename}.out')
    os.remove(f'{result.filename}.tar.gz')
    os.remove('pcseg-0')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_dalton_first_hyperpolarizability(datafiles):
    hf = dp.QCMethod('HF')
    basis = dp.Basis(basis='pcseg-0')
    prop = dp.Property(first_hyperpolarizability=True)
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    result = dp.dalton.compute(water, basis, hf, prop)
    ref_beta = np.array([[[0., 0., 0.], [-0., -1.23851149, -0.], [0., -0., -18.90903982]],
                         [[0., -1.2385114, -0.], [-1.2385114, -0., 0.], [-0., 0., -0.]],
                         [[0., -0., -18.90903981], [-0., 0., -0.], [-18.90903981, -0., 0.]]])
    np.testing.assert_allclose(result.first_hyperpolarizability, ref_beta)
    os.remove(f'{result.filename}.dal')
    os.remove(f'{result.filename}.mol')
    os.remove(f'{result.filename}.out')
    os.remove(f'{result.filename}.tar.gz')
    os.remove('pcseg-0')


def test_dalton_hfc():
    dft = dp.QCMethod('DFT', 'BP86')
    mol = dp.Molecule(atoms=textwrap.dedent("""Ti    0.000000  0.000000   0.000000
                                               F     1.756834  0.000000   0.000000
                                               F    -0.878417  1.521463   0.000000
                                               F    -0.878417 -1.521463   0.000000"""))
    basis = dp.Basis(basis='STO-3G')
    prop = dp.Property(energy=True, hyperfine_couplings={'atoms': [1, 2]})
    result = dp.dalton.compute(mol, basis, dft, prop)
    np.testing.assert_allclose(result.energy, -1136.250771376731)
    np.testing.assert_allclose(result.hyperfine_couplings.polarization, [0.395462, -0.006226], atol=1e-5)
    np.testing.assert_allclose(result.hyperfine_couplings.direct, [14.941623, 0.318802], atol=1e-5)
    np.testing.assert_allclose(result.hyperfine_couplings.total, [15.337085, 0.312577], atol=1e-5)
    os.remove(f'{result.filename}.dal')
    os.remove(f'{result.filename}.mol')
    os.remove(f'{result.filename}.out')
    os.remove(f'{result.filename}.tar.gz')
    os.remove('STO-3G')


@pytest.mark.datafiles(
    pytest.DATADIR / 'water.xyz', )
def test_lsdalton_program(datafiles):
    b3lyp = dp.QCMethod(qc_method='DFT', xc_functional='B3LYP', coulomb='DF', exchange='ADMM')
    basis = dp.Basis(basis='pcseg-0', ri='def2-universal-JKFIT', admm='admm-1')
    # Geometry optimization
    geo = dp.Property(geometry_optimization=True)
    water = dp.Molecule(input_file=(datafiles / 'water.xyz'))
    result = dp.lsdalton.compute(water, basis, b3lyp, geo)
    ref_geometry = np.array([[0.1006425273649375, -0.0, -4.62e-14], [0.7082807363175291, -0.0, 0.7948045550166909],
                             [0.7082807363175332, -0.0, -0.7948045550166447]])
    np.testing.assert_allclose(result.energy, -76.143018932617, atol=1e-8)
    np.testing.assert_allclose(result.final_geometry, ref_geometry, atol=1e-5)
    water.coordinates = result.final_geometry
    os.remove(f'{result.filename}.dal')
    os.remove(f'{result.filename}.mol')
    os.remove(f'{result.filename}.out')
    os.remove(f'{result.filename}.molecule_out.xyz')
    os.remove(f'{result.filename}.tar.gz')
    # Excitation energies
    exci = dp.Property(excitation_energies=True)
    result = dp.lsdalton.compute(water, basis, b3lyp, exci)
    ref_excitation_energies = [6.9031199755, 9.1249065328, 9.1885716527, 11.5216193097, 13.6848461475]
    ref_oscillator_strengths = [0.00561954, 0.0, 0.08407087, 0.08261734, 0.38885365]
    np.testing.assert_allclose(result.excitation_energies, ref_excitation_energies, atol=2e-4)
    np.testing.assert_allclose(result.oscillator_strengths, ref_oscillator_strengths, atol=2e-4)
    os.remove(f'{result.filename}.dal')
    os.remove(f'{result.filename}.mol')
    os.remove(f'{result.filename}.out')
    os.remove(f'{result.filename}.tar.gz')
    os.remove('pcseg-0')
    os.remove('def2-universal-JKFIT')
    os.remove('admm-1')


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
def test_pylsdalton_integrals(datafiles):
    """Integrals."""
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


@pytest.mark.datafiles(
    pytest.DATADIR / 'water_opt.xyz', )
def test_ir_raman(datafiles):
    """IR and Raman calculation"""
    # yapf: disable
    ref_hessian = np.array(
        [[0.4179979608391009, 4.597240269481922e-11, -1.787207132763513e-16,
          -0.2089989801603071, -1.3078243384213713e-11, -0.18184786680942328,
          -0.20899898016031004, -3.4097351514262484e-12, 0.18184786680942994],
         [4.597240269481922e-11, -1.916231151033454e-06, -3.916551645655743e-17,
          -2.480066075144176e-13, 9.567768217283446e-07, -3.1429400332505866e-11,
          -2.4803023749050665e-13, 9.567768166213186e-07, 3.1429439485008946e-11],
         [-1.787207132763513e-16, -3.916551645655743e-17, 0.7009202724206388,
          -0.24978025704130696, 4.351495621329489e-12, -0.35046013602377635,
          0.24978025704131374, -2.3025666415707368e-12, -0.3504601360237835],
         [-0.2089989801603071, -2.480066075144176e-13, -0.24978025704130696,
          0.1935105203845061, 9.708906587183846e-12, 0.21581406171546658,
          0.015488459775816501, -2.240727273814105e-12, 0.03396619490607261],
         [-1.3078243384213713e-11, 9.567768217283446e-07, 4.351495621329489e-12,
          9.708906587183846e-12, -1.0080268589562902e-06, 1.5372179716545295e-11,
          -2.1030530718976464e-12, 5.12500835936347e-08, -1.6057232978767714e-11],
         [-0.18184786680942328, -3.1429400332505866e-11, -0.35046013602377635,
          0.21581406171546658, 1.5372179716545295e-11, 0.38517809626514843,
          -0.03396619499656099, 2.2456793702100777e-11, -0.03471796024134734],
         [-0.20899898016031004, -2.4803023749050665e-13, 0.24978025704131374,
          0.015488459775816501, -2.1030530718976464e-12, -0.03396619499656099,
          0.19351052038449912, 5.650462425232104e-12, -0.21581406171548217],
         [-3.4097351514262484e-12, 9.567768166213186e-07, -2.3025666415707368e-12,
          -2.240727273814105e-12, 5.12500835936347e-08, 2.2456793702100777e-11,
          5.650462425232104e-12, -1.0080268848938756e-06, -1.5372206506243435e-11],
         [0.18184786680942994, 3.1429439485008946e-11, -0.3504601360237835,
          0.03396619490607261, -1.6057232978767714e-11, -0.03471796024134734,
          -0.21581406171548217, -1.5372206506243435e-11, 0.38517809626515165]]
    )
    ref_dipole_gradients = np.array(
        [[0.4171292002495422, 2.003412481902576e-11, -3.596821735699057e-14],
         [2.6866043499501784e-10, 0.9154224965231719, 3.779864280820223e-18],
         [4.3231545188322784e-15, 1.4866940618719938e-11, 0.5518838782963273],
         [-0.20856460012477016, -1.757435450563522e-11, 0.12955042701613118],
         [-1.3433022970027398e-10, -0.45771124826159415, -1.1625058984855846e-10],
         [0.07733194628562962, 2.391801191652093e-11, -0.2759419391481778],
         [-0.20856460012478534, -2.4597703133821896e-12, -0.12955042701614128],
         [-1.34330205294736e-10, -0.4577112482615918, 1.1625058606871043e-10],
         [-0.07733194628562891, -3.8784952535241054e-11, -0.2759419391481804]]
    )
    ref_polarizability_gradients = np.array(
        [[[6.130330194817337, 1.4398652977853871e-10, 1.085337900201567e-13],
          [1.4398652977853871e-10, -0.5067981296877658, 2.3522135143666447e-16],
          [1.085337900201567e-13, 2.3522135143666447e-16, 6.154145466646408]],
         [[-7.317150130690141e-10, 2.32970311216172, -3.1394096125579907e-16],
          [2.32970311216172, -5.612531941347934e-10, -3.6664798801399067e-13],
          [-3.1394096125579907e-16, -3.6664798801399067e-13, -2.027270917846008e-09]],
         [[-2.1759990117826804e-14, 2.232825849930165e-16, 4.806098554546317],
          [2.232825849930165e-16, 1.454290216061041e-15, 8.15290627610043e-10],
          [4.806098554546317, 8.15290627610043e-10, -1.1653988939578698e-12]],
         [[-3.0651650974088724, -7.199326950434005e-11, -2.7215265334734466],
          [-7.199326950434005e-11, 0.2533990648438953, -3.603988898412281e-10],
          [-2.7215265334734466, -3.603988898412281e-10, -3.077072733323348]],
         [[3.658575407477692e-10, -1.1648515560808668, 1.0915842499079552e-10],
          [-1.1648515560808668, 2.8062674462670887e-10, -1.8390395773712909],
          [1.0915842499079552e-10, -1.8390395773712909, 1.0136357646279874e-09]],
         [[-0.7882476810764802, -2.568931960958996e-10, -2.4030492772733547],
          [-2.568931960958996e-10, 0.3496304289670143, -4.076454668662795e-10],
          [-2.4030492772733547, -4.076454668662795e-10, -5.855866924711051]],
         [[-3.0651650974086975, -7.199326027425372e-11, 2.721526533473344],
          [-7.199326027425372e-11, 0.253399064843899, 3.6039865461984156e-10],
          [2.721526533473344, 3.6039865461984156e-10, -3.077072733323435]],
         [[3.658574723212201e-10, -1.164851556080872, -1.091581110498379e-10],
          [-1.164851556080872, 2.806264495080762e-10, 1.839039577371656],
          [-1.091581110498379e-10, 1.839039577371656, 1.0136351532182234e-09]],
         [[0.7882476810765124, 2.5689297281329516e-10, -2.403049277272231],
          [2.5689297281329516e-10, -0.34963042896701, -4.0764516074382043e-10],
          [-2.403049277272231, -4.0764516074382043e-10, 5.855866924712902]]]
    )
    # yapf: enable
    hf = dp.QCMethod('HF')
    hf.scf_threshold(threshold=1e-8)
    basis = dp.Basis(basis='pcseg-0', ri='def2-universal-JKFIT', admm='admm-1')
    prop = dp.Property(hessian=True, dipole_gradients=True, polarizability_gradients=True)
    prop.polarizability_gradients(frequencies=[0.01])
    water = dp.Molecule(input_file=(datafiles / 'water_opt.xyz'))
    result = dp.lsdalton.compute(water, basis, hf, prop)
    np.testing.assert_allclose(result.hessian, ref_hessian, atol=1e-8)
    np.testing.assert_allclose(result.dipole_gradients, ref_dipole_gradients, atol=1e-8)
    np.testing.assert_allclose(result.polarizability_gradients.values[0], ref_polarizability_gradients, atol=1e-8)
    assert result.polarizability_gradients.frequencies[0] == 0.01
    os.remove(f'{result.filename}.mol')
    os.remove(f'{result.filename}.dal')
    os.remove(f'{result.filename}.out')
    os.remove(f'{result.filename}.tar.gz')
    os.remove(f'{result.filename}.rsp_tensor')
    os.remove('pcseg-0')
    os.remove('def2-universal-JKFIT')
    os.remove('admm-1')
