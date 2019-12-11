from typing import Callable

import numpy as np

from .constants import au2gm, const_c_light, hartree2eV
from .postprocess import PostProcess


def lorentzian(x: np.ndarray, x0: float, broadening_factor: float) -> np.ndarray:
    """Normalized Lorentzian broadening function.

    Args:
      x: Where to evaluate the Lorentzian.
      x0: Center of Lorentzian.
      broadening_factor: Width of Lorentzian.

    Returns:
      A Lorentzian.
    """
    return broadening_factor / (np.pi * (broadening_factor**2 + (x - x0)**2))


def gaussian(x: np.ndarray, x0: float, broadening_factor: float) -> np.ndarray:
    """Normalized Gaussian broadening function.

    Args:
      x: Where to evaluate the Gaussian.
      x0: Center of Gaussian.
      broadening_factor: Width of Gaussian.

    Returns:
      A Gaussian.
    """
    return np.exp(-0.5 * ((x - x0) / broadening_factor)**2) / (broadening_factor * np.sqrt(2 * np.pi))


def convolute_opa(
        output: PostProcess,
        frequencies: np.ndarray,
        broadening_function: Callable[[np.ndarray, float, float], np.ndarray] = gaussian,
        broadening_factor: float = 0.4,
) -> np.ndarray:
    """Convolute one-photon absorption.
    The convolution is made following the guide on https://gaussian.com/uvvisplot/

    Args:
      output: PostProcess class containing excitation energies and oscillator strengths.
      frequencies: Frequency windows for the spectrum given in eV.
      broadening_function: Broadening function.
      broadening_factor: Broadening factor given in eV.

    Returns:
      Absorptivity in units of L / ( mol * cm ).
    """
    result = np.zeros(frequencies.shape[0])
    broadening_factor = broadening_factor / hartree2eV
    frequencies = frequencies / hartree2eV
    excitation_energies = output.excitation_energies / hartree2eV

    # 1.3062974e8 is a magic number, how the units work out is witchcraft.
    # See https://gaussian.com/uvvisplot/ for origin of the number.
    # 219474.63 is to convert the broadening factor from the normalization of the Gaussian,
    # from eV to cm^-1, to match the unit of 1.3062974e8.
    # np.sqrt(np.pi) is a correction to 1.3062974e8, because the Gaussian have been normalized.
    prefactor = 1.3062974e8 / 219474.63 * np.sqrt(np.pi)

    for excitation_energy, oscillator_strength in zip(excitation_energies, output.oscillator_strengths):
        result += (prefactor * oscillator_strength *
                   broadening_function(frequencies, excitation_energy, broadening_factor))
    return result


def convolute_tpa(
        output: PostProcess,
        frequencies: np.ndarray,
        broadening_function: Callable[[np.ndarray, float, float], np.ndarray] = lorentzian,
        broadening_factor: float = 0.1,
) -> np.ndarray:
    """Convolute two-photon absorption.

    Args:
      output: PostProcess class containing excitation energies and two photon strengths.
      frequencies: Frequency windows for the spectrum given in eV.
      broadening_function: Broadening function.
      broadening_factor: Broadening factor given in eV.

    Returns:
      Convoluted spectrum in units of GM.
    """
    result = np.zeros(frequencies.shape[0])
    # eV to au.
    frequencies = frequencies / hartree2eV
    excitation_energies = output.excitation_energies / hartree2eV
    broadening_factor = broadening_factor / hartree2eV

    prefactor = 8 * (np.pi**3) * au2gm / (const_c_light**2)

    for excitation_energy, two_photon_strength in zip(excitation_energies, output.two_photon_strengths):
        result += (two_photon_strength * prefactor *
                   broadening_function(2 * frequencies, excitation_energy, broadening_factor) * frequencies**2)
    return result
