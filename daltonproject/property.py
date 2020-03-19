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

from typing import Any, Dict, List, Union


class Property:
    """Define properties to be computed."""

    def __init__(self,
                 energy: bool = False,
                 dipole: bool = False,
                 polarizability: bool = False,
                 first_hyperpolarizability: bool = False,
                 gradient: bool = False,
                 hessian: bool = False,
                 geometry_optimization: bool = False,
                 excitation_energy: bool = False,
                 two_photon_absorption: bool = False,
                 hyperfine_coupling: List[int] = [],
                 dipole_gradient: bool = False,
                 polarizability_gradient: bool = False) -> None:
        """Initialize Property instance.

        Args:
            energy: Activate energy calculation.
            gradient: Activate molecular gradient calculation.
            hessian: Activate molecular Hessian calculation.
            geometry_optimization: Activate geometry optimization.
            excitation_energy: Activate excitation energy calculation.
            two_photon_absorption: Activate two-photon absorption calculation.
            hyperfine_coupling: Activate hyperfine coupling calculation.
            dipole_gradient: Activate dipole gradient calculation.
            polarizability_gradient: Activate polarizability gradient calculation
        """
        self.settings: Dict[str, Any] = {}
        if energy:
            self.energy()
        if dipole:
            self.dipole()
        if polarizability:
            self.polarizability()
        if first_hyperpolarizability:
            self.first_hyperpolarizability()
        if gradient:
            self.gradient()
        if hessian:
            self.hessian()
        if geometry_optimization:
            self.geometry_optimization()
        if excitation_energy:
            self.excitation_energy()
        if two_photon_absorption:
            self.two_photon_absorption()
        if hyperfine_coupling:
            self.hyperfine_coupling(hyperfine_coupling)
        if dipole_gradient:
            self.dipole_gradient()
        if polarizability_gradient:
            self.polarizability_gradients()

    def __repr__(self):
        # use list avoid doing string +=, since it scales quadratically in the number of elements
        repr_items = [f'{self.__class__.__name__}(']
        # used to work out padding
        last_idx = len(self.settings) - 1
        pad = ' ' * (len(self.__class__.__name__) + 1)
        for idx, (key, value) in enumerate(self.settings.items()):
            if idx == last_idx == 0:
                # if last_idx is 0 and idx is 0, then there is only a single
                # element (no padding, no comma, no newline)
                repr_items.append(f'{key}: {value}')
            elif idx == 0:
                # otherwise, we are printing the first normal element (newline and comma, but not padded)
                repr_items.append(f'{key}: {value},\n')
            elif idx == last_idx:
                # otherwise, if we arrive at last_idx (no newline and no comma)
                repr_items.append(f'{pad}{key}: {value}')
            else:
                # otherwise, we are printing a normal element (newline and comma)
                repr_items.append(f'{pad}{key}: {value},\n')
        repr_items.append(')')
        return ''.join(repr_items)

    def energy(self) -> None:
        """Energy."""
        self.settings.update({'energy': True})

    def dipole(self) -> None:
        """Dipole moment."""
        self.settings.update({'dipole': True})

    def polarizability(self) -> None:
        """Polarizability (alpha)."""
        self.settings.update({'polarizability': True})

    def first_hyperpolarizability(self) -> None:
        """First hyperpolarizability (beta)."""
        self.settings.update({'first_hyperpolarizability': True})

    def gradient(self, method: str = 'analytic') -> None:
        """Compute molecular gradient.

        Args:
            method: Method for computing gradient.
        """
        if not isinstance(method, str):
            raise TypeError('Gradient type must be given as a string')
        self.settings.update({'gradient': method.lower()})

    def hessian(self, method: str = 'analytic') -> None:
        """Compute molecular Hessian.

        Args:
            method: Method for computing Hessian.
        """
        if not isinstance(method, str):
            raise TypeError('Hessian type must be given as a string')
        self.settings.update({'hessian': method.lower()})

    def geometry_optimization(self, method: str = 'BFGS') -> None:
        """Geometry optimization.

        Args:
            method: Geometry optimization method.
        """
        if not isinstance(method, str):
            raise TypeError('Optimization method must be given as a string')
        self.settings.update({'geometry_optimization': method.upper()})

    def excitation_energy(self,
                          states: Union[int, List[int]] = 5,
                          triplet: bool = False,
                          cvseparation: List[List[int]] = []) -> None:
        """Compute excitation energies.

        Args:
            states: Number of states.
            triplet: Turns on triplet excitations. Excitations are singlet as default.
        """
        if isinstance(states, int):
            states = [states]
        if not isinstance(states, list):
            raise TypeError('Number of states must be given as an integer '
                            'or list of integers if molecular symmetry is used')
        if not isinstance(triplet, bool):
            raise TypeError('Triplet can be either True or False')
        if cvseparation:
            self.settings.update({'cvseparation': cvseparation})
        self.settings.update({'excitation_energy': states})
        if triplet or 'excitation_energy_triplet' in self.settings:
            if 'two_photon_absorption' in self.settings:
                raise TypeError('Triplet excitations cannot be combined with two-photon absorption.')
            self.settings.update({'excitation_energy_triplet': triplet})

    def two_photon_absorption(self, states: Union[int, List[int]] = 5) -> None:
        """Compute two-photon absorption strengths.

        Args:
            states: Number of states.
        """
        if isinstance(states, int):
            states = [states]
        if not isinstance(states, list):
            raise TypeError('Number of states must be given as an integer '
                            'or list of integers if molecular symmetry is used')
        if 'excitation_energy_triplet' in self.settings:
            if self.settings['excitation_energy_triplet']:
                raise TypeError('Triplet excitations cannot be combined with two-photon absorption.')
        self.settings.update({'two_photon_absorption': states})

    def hyperfine_coupling(self, atoms: List[int]) -> None:
        """Compute hyperfine coupling constants.

        Args:
            atoms: List of atoms by index.
        """
        self.settings.update({'hyperfine_coupling': atoms})

    def dipole_gradient(self) -> None:
        """Compute gradient of the dipole with respect to nuclear displacements in Cartesian coordinates."""
        self.settings.update({'dipole_gradient': True})

    def polarizability_gradients(self, frequencies: Union[float, List[float]] = 0.0) -> None:
        """Compute gradients of the polarizability with respect to nuclear displacements in Cartesian coordinates.

        Args:
            frequencies: Frequencies at which the polarizability will be evaluated (hartree).
        """
        self.settings.update({'polarizability_gradients': True})
        if isinstance(frequencies, float):
            frequencies = [frequencies]
        if not isinstance(frequencies, list):
            raise TypeError('Frequencies must be given as a float or a list of floats.')
        self.settings.update({'polarizability_gradient_frequencies': frequencies})
