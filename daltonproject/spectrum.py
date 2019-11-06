import numpy as np

from .constants import au2gm, c, hartree2eV


def lorentzian(x: np.ndarray, x0: float, broadening_factor: float) -> np.ndarray:
    """Normalized Lorentzian broadening function.

    Args:
      x: Where to evaluate the Lorentzian.
      x0: Center of Lorentzian.
      broadening_factor: Width of Lorentzian.

    Returns:
      A Lorentzian.
    """
    return broadening_factor / (np.pi * (broadening_factor ** 2 + (x - x0) ** 2))


def gaussian(x: np.ndarray, x0: float, broadening_factor: float) -> np.ndarray:
    """Normalized Gaussian broadening function.

    Args:
      x: Where to evaluate the Gaussian.
      x0: Center of Gaussian.
      broadening_factor: Width of Gaussian.

    Returns:
      A Gaussian.
    """
    return np.sqrt(np.log(2)) / (broadening_factor * np.sqrt(np.pi)) * np.exp(-np.log(2) * ((x - x0) / broadening_factor) ** 2)


def convolute_tpa(output, frequencies, broadening_function=lorentzian, broadening_factor=0.1):
    """Convolute two-photon absorption.

    Args:
      output:
      frequencies:
      broadening_function:
      broadening_factor:

    Returns:
      ??
    """
    result = np.zeros(frequencies.shape[0])
    # eV to au
    frequencies = frequencies / hartree2eV
    excitation_energies = output.excitation_energies / hartree2eV
    broadening_factor = broadening_factor / hartree2eV

    prefactor = 8 * (np.pi ** 3) * au2gm / (c ** 2)

    for excitation_energy, two_photon_strength in zip(excitation_energies, output.two_photon_strengths):
        result += two_photon_strength * prefactor * broadening_function(2 * frequencies, excitation_energy, broadening_factor) * frequencies ** 2
    return result
