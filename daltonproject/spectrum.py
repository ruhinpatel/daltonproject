#  Copyright (C)  The Dalton Project Developers.
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
#  Contact information can be found on our website: https://www.daltonproject.org/

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import axes
from qcelemental import PhysicalConstantsContext

from .program import OutputParser
from .vibrational_analysis import VibrationalAnalysis

constants = PhysicalConstantsContext('CODATA2018')


def lorentzian(x: np.ndarray, x0: float, broadening_factor: float) -> np.ndarray:
    """Normalized Lorentzian broadening function.

    Args:
        x: Where to evaluate the Lorentzian.
        x0: Center of Lorentzian.
        broadening_factor: Half width at half maximum.

    Returns:
        A Lorentzian.
    """
    return broadening_factor / (np.pi * (broadening_factor**2 + (x - x0)**2))


def gaussian(x: np.ndarray, x0: float, broadening_factor: float) -> np.ndarray:
    """Normalized Gaussian broadening function.

    Args:
        x: Where to evaluate the Gaussian.
        x0: Center of Gaussian.
        broadening_factor: Half width at half maximum.

    Returns:
        A Gaussian.
    """
    normalize_factor = np.sqrt((np.log(2) / broadening_factor**2) / np.pi)
    return normalize_factor * np.exp(-np.log(2) * ((x-x0) / broadening_factor)**2)


def convolute_one_photon_absorption(excitation_energies: np.ndarray,
                                    oscillator_strengths: np.ndarray,
                                    energy_range: np.ndarray,
                                    broadening_function: Callable[[np.ndarray, float, float],
                                                                  np.ndarray] = gaussian,
                                    broadening_factor: float = 0.4) -> np.ndarray:
    """Convolute one-photon absorption.

    The convolution is based on the equations of:
    A. Rizzo, S. Coriani, and K. Ruud,
    in Computational Strategies for Spectroscopy.
    From Small Molecules to Nano Systems,
    edited by V. Barone (John Wiley and Sons, 2012) Chap. 2, pp. 77–135

    Args:
        excitation_energies: Excitation energies in eV.
        oscillator_strengths: Oscillator strengths.
        energy_range: Energy range of the spectrum in eV.
        broadening_function: Broadening function.
        broadening_factor: Broadening factor in eV.

    Returns:
        Convoluted spectrum of molar absorptivity in L / (mol * cm).
    """
    result = np.zeros(energy_range.shape)
    broadening_factor = broadening_factor / constants.hartree2ev
    energy_range = energy_range / constants.hartree2ev
    excitation_energies = excitation_energies / constants.hartree2ev
    # 4.361314937e19 is derived from simplifying the constants:
    # e**2 * pi * N_A / ( 2 * ln(10) * epsilon_0 * m_e * c ) into units of L / ( mol * cm * s )
    # 2 * pi * 6.57968e15 is to convert the broadening factor from au to s**-1 (angular frequency).
    # Combining the two numbers above gives 6628.460563431657 / ( 2 * pi ).
    prefactor = 6628.460563431657 / (2 * np.pi)
    for excitation_energy, oscillator_strength in zip(excitation_energies, oscillator_strengths):
        result += (prefactor * oscillator_strength * energy_range / excitation_energy
                   * broadening_function(energy_range, excitation_energy, broadening_factor))
    return result


def plot_one_photon_absorption(output: OutputParser,
                               ax: axes = None,
                               energy_range: np.ndarray = None,
                               broadening_function: Callable[[np.ndarray, float, float], np.ndarray] = gaussian,
                               broadening_factor: float = 0.4,
                               **plot_kwargs) -> axes:  # pragma: no cover
    """Plot one-photon absorption spectrum.

    Args:
        output: OutputParser object that contains excitation energies in eV
            and oscillator strengths.
        ax: Axes object (matplotlib). If specified, plot will be added to the
            provided Axes object, otherwise a new one is created.
        energy_range: Energy range of the plot in eV. It will be generated
            from the excitation energies if it is not specified.
        broadening_function: Broadening function.
        broadening_factor: Broadening factor in eV.
        plot_kwargs: Optional keyword arguments to be passed directly to the
            matplotlib plot function (for example color='k').

    Returns:
        Axes object with a plot of energy (eV) vs molar absorptivity
        (L / (mol * cm)).
    """
    if ax is None:
        ax = plt.axes()
    if energy_range is None:
        e_min = np.min(output.excitation_energies) - broadening_factor*4
        e_min = max(0, e_min)
        e_max = np.max(output.excitation_energies) + broadening_factor*4
        energy_range = np.arange(e_min, e_max + 1.0e-3, 1.0e-3)
    spectrum = convolute_one_photon_absorption(excitation_energies=output.excitation_energies,
                                               oscillator_strengths=output.oscillator_strengths,
                                               energy_range=energy_range,
                                               broadening_function=broadening_function,
                                               broadening_factor=broadening_factor)
    ax.plot(energy_range, spectrum, **plot_kwargs)
    ax.set_xlabel('Energy (eV)')
    ax.set_ylabel(r'$\epsilon$ ($\mathrm{L}~ \mathrm{mol}^{-1}~ \mathrm{cm}^{-1}$)')
    ax.set_ylim(0, np.max(spectrum) * 1.05)
    ax.set_xlim(np.min(energy_range), np.max(energy_range))
    return ax


def convolute_two_photon_absorption(
        excitation_energies: np.ndarray,
        two_photon_strengths: np.ndarray,
        energy_range: np.ndarray,
        broadening_function: Callable[[np.ndarray, float, float], np.ndarray] = lorentzian,
        broadening_factor: float = 0.1,
) -> np.ndarray:
    """Convolute two-photon absorption.

    Args:
        excitation_energies: Excitation energies in eV.
        two_photon_strengths: Two-photon absorption strengths in au.
        energy_range: Energy range of the spectrum in eV.
        broadening_function: Broadening function.
        broadening_factor: Broadening factor in eV.

    Returns:
        Convoluted spectrum of two-photon absorption cross-section in GM.
    """
    result = np.zeros(energy_range.shape)
    energy_range = energy_range / constants.hartree2ev
    excitation_energies = excitation_energies / constants.hartree2ev
    broadening_factor = broadening_factor / constants.hartree2ev
    au2gm = constants.h / (2 * np.pi) / constants.hartree2J * constants.bohr2cm**4 * 1e50
    prefactor = 8 * (np.pi**3) * au2gm / (constants.c_au**2)
    for excitation_energy, two_photon_strength in zip(excitation_energies, two_photon_strengths):
        result += (prefactor * two_photon_strength * energy_range**2
                   * broadening_function(2 * energy_range, excitation_energy, broadening_factor))
    return result


def plot_two_photon_absorption(output: OutputParser,
                               ax: axes = None,
                               energy_range: np.ndarray = None,
                               broadening_function: Callable[[np.ndarray, float, float], np.ndarray] = gaussian,
                               broadening_factor: float = 0.4,
                               **plot_kwargs) -> axes:  # pragma: no cover
    """Plot two-photon absorption spectrum.

    Args:
        output: OutputParser object that contains excitation energies in eV and
            two-photon absorption strengths in au.
        ax: Axes object (matplotlib). If specified, plot will be added to the
            provided Axes object, otherwise a new one is created.
        energy_range: Energy range of the plot in eV. It will be generated
            from the excitation energies if it is not specified.
        broadening_function: Broadening function.
        broadening_factor: Broadening factor in eV.
        plot_kwargs: Optional keyword arguments to be passed directly to the
            matplotlib plot function (for example color='k').

    Returns:
        Axes object with a plot of energy (eV) vs two-photon absorption
        cross-section (GM).
    """
    if ax is None:
        ax = plt.axes()
    if energy_range is None:
        e_min = (np.min(output.excitation_energies) - broadening_factor*4) / 2
        e_min = max(0, e_min)
        e_max = (np.max(output.excitation_energies) + broadening_factor*4) / 2
        energy_range = np.arange(e_min, e_max + 1.0e-3, 1.0e-3)
    spectrum = convolute_two_photon_absorption(excitation_energies=output.excitation_energies,
                                               two_photon_strengths=output.two_photon_strengths,
                                               energy_range=energy_range,
                                               broadening_function=broadening_function,
                                               broadening_factor=broadening_factor)
    ax.plot(energy_range, spectrum, **plot_kwargs)
    ax.set_xlabel('Energy (eV)')
    ax.set_ylabel(r'$\sigma^{\mathrm{2PA}}$ (GM)')
    ax.set_ylim(0, np.max(spectrum) * 1.05)
    ax.set_xlim(np.min(energy_range), np.max(energy_range))
    return ax


def convolute_ir_absorption(vibrational_frequencies: np.ndarray,
                            ir_intensities: np.ndarray,
                            energy_range: np.ndarray,
                            broadening_function: Callable[[np.ndarray, float, float], np.ndarray] = lorentzian,
                            broadening_factor: float = 3.0) -> np.ndarray:
    """Convolute IR absorption.

    Args:
        vibrational_frequencies: Vibrational frequencies in cm^-1.
        ir_intensities: IR intensities in km/mol.
        energy_range: Energy range of the spectrum in cm^-1.
        broadening_function: Broadening function.
        broadening_factor: Broadening factor in cm^-1.

    Returns:
        Convoluted spectrum of IR absorption in km/mol.
    """
    result = np.zeros(energy_range.shape)
    for vibrational_frequency, ir_intensity in zip(vibrational_frequencies, ir_intensities):
        result += ir_intensity * broadening_function(energy_range, vibrational_frequency, broadening_factor)
    return result


def plot_ir_absorption(vibrational_analysis: VibrationalAnalysis,
                       ax: axes = None,
                       energy_range: np.ndarray = None,
                       broadening_function: Callable[[np.ndarray, float, float], np.ndarray] = lorentzian,
                       broadening_factor: float = 3.0,
                       **plot_kwargs) -> axes:  # pragma: no cover
    """Plot IR spectrum.

    Args:
        vibrational_analysis: VibrationalAnalysis object that contains
            frequencies in cm^-1 and IR intensities in km/mol.
        ax: Axes object (matplotlib). If specified, plot will be added to the
            provided Axes object, otherwise a new one is created.
        energy_range: Energy range of the plot in cm^-1. It will be generated
            from the vibrational frequencies if it is not specified.
        broadening_function: Broadening function.
        broadening_factor: Broadening factor in cm^-1.
        plot_kwargs: Optional keyword arguments to be passed directly to the
            matplotlib plot function (for example color='k').

    Returns:
        Axes object with a plot of energy (cm^-1) vs molar absorptivity
        (km/mol).
    """
    if ax is None:
        ax = plt.axes()
    if energy_range is None:
        f_min = np.min(vibrational_analysis.frequencies) - broadening_factor*4 - 100.0
        f_min = max(0, f_min)
        f_max = np.max(vibrational_analysis.frequencies) + broadening_factor*4 + 100.0
        energy_range = np.arange(f_min, f_max + 0.1, 0.1)
    spectrum = convolute_ir_absorption(vibrational_frequencies=vibrational_analysis.frequencies,
                                       ir_intensities=vibrational_analysis.ir_intensities,
                                       energy_range=energy_range,
                                       broadening_function=broadening_function,
                                       broadening_factor=broadening_factor)
    ax.plot(energy_range, spectrum, **plot_kwargs)
    ax.set_xlabel(r'Wavenumber (cm$^{-1}$)')
    ax.set_ylabel(r'$\epsilon$ (km/mol)')
    ax.set_ylim(0, np.max(spectrum) * 1.05)
    ax.set_xlim(np.min(energy_range), np.max(energy_range))
    return ax


def convolute_raman_scattering(vibrational_frequencies: np.ndarray,
                               raman_intensities: np.ndarray,
                               energy_range: np.ndarray,
                               broadening_function: Callable[[np.ndarray, float, float], np.ndarray] = lorentzian,
                               broadening_factor: float = 3.0) -> np.ndarray:
    """Convolute Raman scattering.

    Args:
        vibrational_frequencies: Vibrational frequencies in cm^-1.
        raman_intensities: Raman intensities in C^4*s^3/(J*m^2*kg).
        energy_range: Energy range of the spectrum in cm^-1.
        broadening_function: Broadening function.
        broadening_factor: Broadening factor in cm^-1.

    Returns:
        Convoluted spectrum of Raman scattering in C^4*s^3/(J*m^2*kg).
    """
    result = np.zeros(energy_range.shape[0])
    for vibrational_frequency, raman_intensity in zip(vibrational_frequencies, raman_intensities):
        result += raman_intensity * broadening_function(energy_range, vibrational_frequency, broadening_factor)
    return result


def plot_raman_scattering(vibrational_analysis: VibrationalAnalysis,
                          ax: axes = None,
                          energy_range: np.ndarray = None,
                          broadening_function: Callable[[np.ndarray, float, float], np.ndarray] = lorentzian,
                          broadening_factor: float = 3.0,
                          **plot_kwargs) -> axes:  # pragma: no cover
    """Plot Raman spectrum.

    Args:
        vibrational_analysis: VibrationalAnalysis object that contains
            frequencies in cm^-1 and Raman intensities in C^4*s^3/(J*m^2*kg).
        ax: Axes object (matplotlib). If specified, plot will be added to the
            provided Axes object, otherwise a new one is created.
        energy_range: Energy range of the plot in cm^-1. It will be generated
            from the vibrational frequencies if it is not specified.
        broadening_function: Broadening function.
        broadening_factor: Broadening factor in cm^-1.
        plot_kwargs: Optional keyword arguments to be passed directly to the
            matplotlib plot function (for example color='k').

    Returns:
        Axes object with a plot of energy (cm^-1) vs Raman scattering
        cross-section (C^4*s^3/(J*m^2*kg)).
    """
    if ax is None:
        ax = plt.axes()
    if energy_range is None:
        f_min = np.min(vibrational_analysis.frequencies) - broadening_factor*4 - 100.0
        f_min = max(0, f_min)
        f_max = np.max(vibrational_analysis.frequencies) + broadening_factor*4 + 100.0
        energy_range = np.arange(f_min, f_max + 0.1, 0.1)
    spectrum = convolute_raman_scattering(vibrational_frequencies=vibrational_analysis.frequencies,
                                          raman_intensities=vibrational_analysis.raman_intensities,
                                          energy_range=energy_range,
                                          broadening_function=broadening_function,
                                          broadening_factor=broadening_factor)
    ax.plot(energy_range, spectrum, **plot_kwargs)
    ax.set_xlabel(r'Wavenumber (cm$^{-1}$)')
    ax.set_ylabel(r'$\sigma$ (C$^{4}$s$^{3}$ / Jm$^{2}$kg)')
    ax.set_ylim(0, np.max(spectrum) * 1.05)
    ax.set_xlim(np.min(energy_range), np.max(energy_range))
    return ax
