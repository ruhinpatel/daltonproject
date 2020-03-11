import numpy as np
import pytest

from daltonproject import spectrum


def test_normalization():
    freq = np.linspace(0.0, 10.0, 20000)
    gaussian = spectrum.gaussian(freq, 5.0, 0.6)
    np.testing.assert_allclose(np.trapz(gaussian, freq), 1.0)


def test_opa_convolution():
    excitation_energies = np.array([4.3587, 6.4307, 8.0472])
    oscillator_strengths = np.array([0.0002, 0.5035, 0.0061])
    max_abs = np.max(
        spectrum.convolute_one_photon_absorption(excitation_energies,
                                                 oscillator_strengths,
                                                 np.linspace(2, 15, 300),
                                                 broadening_factor=0.325))
    assert max_abs == pytest.approx(20900.925174314107)
    max_abs = np.max(
        spectrum.convolute_one_photon_absorption(excitation_energies,
                                                 oscillator_strengths,
                                                 np.linspace(7.4, 15, 300),
                                                 broadening_factor=0.325))
    assert max_abs == pytest.approx(253.20571306999807)


def test_tpa_convolution():
    excitation_energies = np.array([9.21080934, 12.0584537, 12.58553825, 13.41155621, 16.55956801])
    two_photon_strengths = np.array([1.18, 2.48, 6.39, 14.2, 14.9])
    ref_cross_sections = np.array([0.07456077, 0.29702821, 0.77662478, 1.88744448, 2.99770944])
    two_photon_cross_sections = spectrum.convolute_two_photon_absorption(excitation_energies, two_photon_strengths,
                                                                         excitation_energies / 2.0),
    np.testing.assert_allclose(two_photon_cross_sections[0], ref_cross_sections, atol=1e-5)


def test_ir_convolution():
    frequencies = np.array([3774.187199, 3770.35119618, 1577.93730109, 1216.70365105, 1093.29384871, 168.67330713])
    ir_intensities = np.array(
        [2.10071516e+02, 7.52553817e-04, 2.80414728e-07, 1.55368499e+02, 1.00028560e-07, 4.70322951e+02])
    ref_spectrum = np.array([
        0.015895411988528847, 0.45365550722307635, 0.008631619059150095, 0.0028239868902639716,
        0.002003876788511048, 0.0038346984422719848, 0.5155908147589735, 0.004746604801380119,
        0.001271468631916668, 0.0006562947827121876, 0.00043945697105137946, 0.0003432443869410713,
        0.00030239744057617595, 0.00029901226309270027, 0.00033542440683816935, 0.0004373685212177042,
        0.0006950404048936692, 0.0015067695724831935, 0.006673922440045344, 0.2971151706198134
    ])
    energy_range = np.arange(0.0, 4000.0, 200.0)
    ir_spectrum = spectrum.convolute_ir_absorption(frequencies, ir_intensities, energy_range)
    np.testing.assert_allclose(ir_spectrum, ref_spectrum)


def test_raman_convolution():
    frequencies = np.array([3774.187199, 3770.35119618, 1577.93730109, 1216.70365105, 1093.29384871, 168.67330713])
    raman_intensities = np.array(
        [6.78861941e-34, 1.89116350e-28, 7.86634131e-31, 1.22282130e-39, 1.03587278e-30, 7.50155206e-44])
    energy_range = np.arange(0.0, 4000.0, 200.0)
    ref_spectrum = np.array([
        1.3833184976543463e-35, 1.5802295352312314e-35, 1.8497648714365704e-35, 2.2817821474785457e-35,
        3.320782704190422e-35, 1.3931265777122326e-34, 1.194007275312175e-34, 6.637526201420848e-35,
        1.557392900186455e-33, 6.372827928528889e-35, 6.304101094406833e-35, 7.598180863782217e-35,
        9.7860105277087e-35, 1.330007610056157e-34, 1.9263876235071296e-34, 3.0495471173559185e-34,
        5.556518919984158e-34, 1.3169883306505906e-33, 6.221580431084016e-33, 2.0335972093883548e-31
    ])
    raman_spectrum = spectrum.convolute_raman_scattering(frequencies, raman_intensities, energy_range)
    np.testing.assert_allclose(raman_spectrum, ref_spectrum)
