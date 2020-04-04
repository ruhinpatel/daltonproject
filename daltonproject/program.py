"""Classes and functions related to interfaces to executable programs.

Defines methods that are required for interfaces to external programs that will
run as executables and produce output that will be parsed."""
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

import hashlib
import subprocess as sp
from abc import ABC, abstractmethod
from typing import Dict, List, NamedTuple, Tuple, Union

import numpy as np

from .basis import Basis
from .molecule import Molecule
from .property import Property
from .qcmethod import QCMethod


def run(command: List[str]) -> Tuple[str, str, int]:
    """Run a command.

    Args:
        command: Commands with arguments given as a list of strings.

    Returns:
        Standard output, standard error, and return code.
    """
    if not isinstance(command, list):
        raise TypeError(f'Expected list, {type(command).__name__} found.')
    for i, item in enumerate(command):
        if not isinstance(item, str):
            raise TypeError(f'List item {i}: expected str instance, {type(command).__name__} found.')
    result = sp.run(command, stdout=sp.PIPE, stderr=sp.PIPE, encoding='utf-8')
    return result.stdout, result.stderr, result.returncode


def unique_filename(strings: List[str]) -> str:
    """Create a unique filename based on a list of strings.

    Args:
        strings: List of strings.

    Returns:
        Unique filename.
    """
    if not isinstance(strings, list):
        raise TypeError(f'Expected list, {type(strings).__name__} found.')
    for i, string in enumerate(strings):
        if not isinstance(string, str):
            raise TypeError(f'List item {i}: expected str instance, {type(string).__name__} found.')
    return hashlib.sha1(''.join(strings).encode('utf-8')).hexdigest()


class NumOrbitals(NamedTuple):
    tot_num_orbitals: int
    num_orbitals_per_sym: List[int]


class NumBasisFunctions(NamedTuple):
    tot_num_basis_functions: int
    num_basis_functions_per_sym: List[int]


class OrbitalEnergies(NamedTuple):
    orbital_energies: np.ndarray
    orbital_energies_per_sym: Dict[str, np.ndarray]


class OrbitalEnergy(NamedTuple):
    orbital_energy: float
    symmetry: str


class OrbitalCoefficients(NamedTuple):
    orbital_coefficients: np.ndarray
    orbital_coefficients_per_sym: Dict[str, np.ndarray]


class ExcitationEnergies(NamedTuple):
    excitation_energies: np.ndarray
    excitation_energies_per_sym: Dict[str, np.ndarray]


class OscillatorStrengths(NamedTuple):
    oscillator_strengths: np.ndarray
    oscillator_strengths_per_sym: Dict[str, np.ndarray]


class HyperfineCouplings(NamedTuple):
    polarization: np.ndarray
    direct: np.ndarray
    total: np.ndarray


class PolarizabilityGradients(NamedTuple):
    frequencies: np.ndarray
    values: np.ndarray


class OutputParser(ABC):
    """Abstract OutputParser class.

     The implementation of this class defines methods for parsing output files
     produced by a program.
     """

    @property
    @abstractmethod
    def filename(self) -> str:
        pass

    @property
    @abstractmethod
    def energy(self) -> float:
        pass

    @property
    @abstractmethod
    def dipole(self) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def polarizability(self) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def first_hyperpolarizability(self) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def electronic_energy(self) -> float:
        pass

    @property
    @abstractmethod
    def nuclear_repulsion_energy(self) -> float:
        pass

    @property
    @abstractmethod
    def num_electrons(self) -> int:
        pass

    @property
    @abstractmethod
    def num_orbitals(self) -> Union[int, NumOrbitals]:
        pass

    @property
    @abstractmethod
    def num_basis_functions(self) -> Union[int, NumBasisFunctions]:
        pass

    @property
    @abstractmethod
    def mo_energies(self) -> OrbitalEnergies:
        pass

    @property
    @abstractmethod
    def homo_energy(self) -> OrbitalEnergy:
        pass

    @property
    @abstractmethod
    def lumo_energy(self) -> OrbitalEnergy:
        pass

    @property
    @abstractmethod
    def orbital_coefficients(self) -> Union[np.ndarray, Dict[int, np.ndarray]]:
        pass

    @property
    @abstractmethod
    def natural_occupations(self) -> Union[np.ndarray, Dict[int, np.ndarray]]:
        pass

    @property
    @abstractmethod
    def gradients(self) -> np.ndarray:
        """Gradients with respect to nuclear displacements in Cartesian coordinates."""
        pass

    @property
    @abstractmethod
    def hessian(self) -> np.ndarray:
        """Second derivatives with respect to nuclear displacements in Cartesian coordinates."""
        pass

    @property
    @abstractmethod
    def dipole_gradients(self) -> np.ndarray:
        """Gradients of dipole moment with respect to nuclear displacements in Cartesian coordinates."""
        pass

    @property
    @abstractmethod
    def polarizability_gradients(self) -> PolarizabilityGradients:
        """Gradients of the polarizability with respect to nuclear displacements in Cartesian coordinates."""
        pass

    @property
    @abstractmethod
    def final_geometry(self) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def excitation_energies(self) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def oscillator_strengths(self) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def two_photon_tensors(self) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def two_photon_strengths(self) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def two_photon_cross_sections(self) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def hyperfine_couplings(self) -> HyperfineCouplings:
        pass


class Program(ABC):
    """Abstract executable program interface."""

    @staticmethod
    @abstractmethod
    def compute(molecule: Molecule,
                basis: Basis,
                qc_method: QCMethod,
                properties: Property,
                filename: str = None,
                force_recompute: bool = False) -> OutputParser:
        """Compute method.

        The implementation of this method writes input files, executes a
        calculation, and returns an instance of OutputParser type.
        """
        pass


def validate_compute_args(molecule, basis, qc_method, properties, filename, force_recompute):
    """Check that arguments to __init__ are correct type."""
    if not isinstance(molecule, Molecule):
        raise TypeError('Argument molecule must be an instance of the Molecule class.')
    if not isinstance(basis, Basis):
        raise TypeError('Argument basis must be an instance of the Basis class.')
    if not isinstance(qc_method, QCMethod):
        raise TypeError('Argument qc_method must be a instance of the QCMethod class.')
    if not isinstance(properties, Property):
        raise TypeError('Argument properties must be an instance of the Property class.')
    if filename and not isinstance(filename, str):
        raise TypeError('Argument filename must be of type str.')
    if force_recompute and not isinstance(force_recompute, bool):
        raise TypeError('Argument force_recompute must be of type bool.')
