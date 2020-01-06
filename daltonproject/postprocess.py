from typing import Callable, Union

import numpy as np

from .qcprogram import QCProgram
from .spectrum import convolute_one_photon_absorption, convolute_two_photon_absorption, gaussian, lorentzian


class PostProcess:
    """Class for handling post-processing of results produced by the given program.
    """
    def __init__(self, program: QCProgram, output: str) -> None:
        """Initialize PostProcess class.

        Args:
          program: QCProgram object.
          output: Name of output files without extension.
        """
        self.program = program
        self.output = output

    @property
    def energy(self):
        return self.program.energy(self.output)

    @property
    def electronic_energy(self):
        return self.program.electronic_energy(self.output)

    @property
    def nuclear_repulsion_energy(self):
        return self.program.nuclear_repulsion_energy(self.output)

    @property
    def num_electrons(self):
        return self.program.num_electrons(self.output)

    @property
    def num_orbitals(self):
        return self.program.num_orbitals(self.output)

    @property
    def mo_energies(self):
        return self.program.mo_energies(self.output)

    @property
    def final_geometry(self):
        return self.program.final_geometry(self.output)

    @property
    def excitation_energies(self):
        return self.program.excitation_energies(self.output)

    @property
    def oscillator_strengths(self):
        return self.program.oscillator_strengths(self.output)

    @property
    def two_photon_strengths(self):
        return self.program.two_photon_strengths(self.output)

    @property
    def two_photon_cross_sections(self):
        return self.program.two_photon_cross_sections(self.output)

    @property
    def hyperfine_coupling(self):
        return self.program.hyperfine_coupling(self.output)

    def convolute_opa(self,
                      frequencies: np.ndarray,
                      broadening_function: Union[str, Callable[[np.ndarray, float, float], np.ndarray]] = 'gaussian',
                      broadening_factor: float = 0.4):
        """Convolute one-photon absorption.

        Args:
          frequencies: Frequency windows for the spectrum given in eV.
          broadening_function: Broadening function.
          broadening_factor: Broadening factor given in eV.

        Returns:
          Absorptivity in units of L / ( mol * cm ).
        """
        if isinstance(broadening_function, str):
            if broadening_function.lower() == 'gaussian':
                broadening_function = gaussian
            elif broadening_function.lower() == 'lorentzian':
                broadening_function = lorentzian
            else:
                raise ValueError(f'The given name of broadening function; {broadening_function}; is not valid.')
        excitation_energies = self.excitation_energies
        oscillator_strengths = self.oscillator_strengths
        return convolute_one_photon_absorption(excitation_energies,
                                               oscillator_strengths,
                                               frequencies,
                                               broadening_function=broadening_function,
                                               broadening_factor=broadening_factor)

    def convolute_tpa(self,
                      frequencies: np.ndarray,
                      broadening_function: Union[str, Callable[[np.ndarray, float, float], np.ndarray]] = 'gaussian',
                      broadening_factor: float = 0.1):
        """Convolute one-photon absorption.

        Args:
          frequencies: Frequency windows for the spectrum given in eV.
          broadening_function: Broadening function.
          broadening_factor: Broadening factor given in eV.

        Returns:
          Convoluted spectrum in units of GM.
        """
        if isinstance(broadening_function, str):
            if broadening_function.lower() == 'gaussian':
                broadening_function = gaussian
            elif broadening_function.lower() == 'lorentzian':
                broadening_function = lorentzian
            else:
                raise ValueError(f'The given name of broadening function; {broadening_function}; is not valid.')
        excitation_energies = self.excitation_energies
        two_photon_strengths = self.two_photon_strengths
        return convolute_two_photon_absorption(excitation_energies,
                                               two_photon_strengths,
                                               frequencies,
                                               broadening_function=broadening_function,
                                               broadening_factor=broadening_factor)
