"""Parse LSDalton output files"""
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

import os
import re
import warnings
from typing import Dict, List, Union

import numpy as np
from qcelemental import PhysicalConstantsContext

from ..program import HyperfineCoupling, NumBasisFunctions, NumOrbitals, OrbitalEnergies, OrbitalEnergy
from ..program import OutputParser as AbstractOutputParser
from ..program import PolarizabilityGradient

constants = PhysicalConstantsContext('CODATA2018')


class OutputParser(AbstractOutputParser):
    """Parse LSDalton output files."""

    def __init__(self, filename: str) -> None:
        self._filename = filename
        if not os.path.isfile(f'{self.filename}.out'):
            warnings.warn(f'{self.filename}.out not found, some functionality will not be available.')
        if not os.path.isfile(f'{self.filename}.tar.gz'):
            warnings.warn(f'{self.filename}.tar.gz not found, some functionality will not be available.')
        if not os.path.isfile(f'{self.filename}.molecule_out.xyz'):
            warnings.warn(f'{self.filename}.molecule_out.xyz not found, some functionality will not be available.')
        if not os.path.isfile(f'{self.filename}.rsp_tensor'):
            warnings.warn(f'{self.filename}.rsp_tensor not found, some functionality will not be available.')

    @property
    def filename(self) -> str:
        """Name of the LSDalton output files without the extension."""
        return self._filename

    @property
    def energy(self) -> float:
        """Extract the final energy from LSDalton output file."""
        with open(f'{self.filename}.out', 'r') as output_file:
            match = re.findall(pattern=r'\n.*Final.*energy: +(.*)\n', string=output_file.read())
        if not match:
            raise Exception(f'Energy not found in {self.filename}.')
        return float(match[-1])

    @property
    def dipole(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def polarizability(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def first_hyperpolarizability(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def electronic_energy(self) -> float:
        """Extract the electronic energy from LSDalton output file."""
        with open(f'{self.filename}.out', 'r') as output_file:
            match = re.findall(pattern=r'\n.*Electronic energy: +(.*)\n', string=output_file.read())
        if not match:
            raise Exception(f'Electronic energy not found in {self.filename}.')
        return float(match[-1])

    @property
    def nuclear_repulsion_energy(self) -> float:
        """Extract the nuclear repulsion energy from LSDalton output file."""
        with open(f'{self.filename}.out', 'r') as output_file:
            match = re.findall(pattern=r'\n.*Nuclear repulsion: +(.*)\n', string=output_file.read())
        if not match:
            raise Exception(f'Nuclear repulsion energy not found in {self.filename}.')
        return float(match[-1])

    @property
    def num_electrons(self) -> int:
        raise NotImplementedError

    @property
    def num_orbitals(self) -> Union[NumOrbitals, int]:
        raise NotImplementedError

    @property
    def num_basis_functions(self) -> Union[NumBasisFunctions, int]:
        raise NotImplementedError

    @property
    def mo_energies(self) -> OrbitalEnergies:
        raise NotImplementedError

    @property
    def homo_energy(self) -> OrbitalEnergy:
        raise NotImplementedError

    @property
    def lumo_energy(self) -> OrbitalEnergy:
        raise NotImplementedError

    @property
    def orbital_coefficients(self) -> Union[np.ndarray, Dict[int, np.ndarray]]:
        raise NotImplementedError

    @property
    def natural_occupations(self) -> Dict[int, List[float]]:
        raise NotImplementedError

    @property
    def gradient(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def hessian(self) -> np.ndarray:
        """Extract molecular hessian from OpenRSP tensor file."""
        rsp_tensor = read_openrsp_tensor(self.filename)
        for prop in rsp_tensor['properties']:
            if prop['operators'] == ['GEO', 'GEO']:
                hessian = prop['values'][0]
                break
        else:
            raise Exception('Hessian not found.')
        hessian = np.triu(hessian) + np.tril(hessian.T, -1)
        return hessian

    @property
    def dipole_gradient(self) -> np.ndarray:
        """Extract Cartesian dipole gradient from OpenRSP tensor file."""
        rsp_tensor = read_openrsp_tensor(self.filename)
        for prop in rsp_tensor['properties']:
            if prop['operators'] == ['GEO', 'EL']:
                dipole_gradient = prop['values'][0]
                break
        else:
            raise Exception('Dipole gradient not found.')
        return dipole_gradient

    @property
    def polarizability_gradients(self) -> List[PolarizabilityGradient]:
        """Extract Cartesian polarizability gradients from OpenRSP tensor file."""
        rsp_tensor = read_openrsp_tensor(self.filename)
        for prop in rsp_tensor['properties']:
            if prop['operators'] == ['GEO', 'EL', 'EL']:
                pol_grads = prop['values']
                pol_freqs = prop['frequencies']
                break
        else:
            raise Exception('Polarizability gradient not found.')
        polarizability_gradients = []
        for pol_grad, pol_freq in zip(pol_grads, pol_freqs):
            # TODO this will symmetrize the polarizability gradients but should
            #      be OK because they are numerically symmetric.
            for i in range(pol_grad.shape[0]):
                pol_grad[i, :, :] = np.triu(pol_grad[i, :, :]) + np.tril(pol_grad[i, :, :].T, -1)
            polarizability_gradient = PolarizabilityGradient(array=pol_grad, frequencies=pol_freq[1:])
            polarizability_gradients.append(polarizability_gradient)
        return polarizability_gradients

    @property
    def final_geometry(self) -> np.ndarray:
        """Extract final geometry from LSDalton output file."""
        with open(f'{self.filename}.molecule_out.xyz', 'r') as xyz_file:
            xyz_output = xyz_file.read()
        lines = xyz_output.split('\n')
        num_atoms = int(lines[0])
        coordinates = []
        for line in lines[2:num_atoms + 2]:
            split_line = line.split()
            coordinates.append([float(value) for value in split_line[1:4]])
        return np.array(coordinates)

    @property
    def excitation_energies(self) -> np.ndarray:
        """Extract one-photon excitation energies from LSDalton output file."""
        excitation_energies = []
        with open(f'{self.filename}.out', 'r') as output_file:
            for line in output_file:
                if 'Excitation              Transition Dipole Moments               Oscillator' in line:
                    output_file.readline()
                    output_file.readline()
                    excitation = output_file.readline().split()
                    while excitation:
                        excitation_energy = float(excitation[0]) * constants.hartree2ev
                        excitation_energies.append(excitation_energy)
                        excitation = output_file.readline().split()
        return np.array(excitation_energies).astype(np.float64)

    @property
    def oscillator_strengths(self) -> np.ndarray:
        """Extract one-photon oscillator strengths from LSDalton output file."""
        oscillator_strengths = []
        with open(f'{self.filename}.out', 'r') as output_file:
            for line in output_file:
                if 'Excitation              Transition Dipole Moments               Oscillator' in line:
                    output_file.readline()
                    output_file.readline()
                    excitation = output_file.readline().split()
                    while excitation:
                        oscillator_strengths.append(excitation[4])
                        excitation = output_file.readline().split()
        return np.array(oscillator_strengths).astype(np.float64)

    @property
    def two_photon_tensors(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def two_photon_strengths(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def two_photon_cross_sections(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def hyperfine_couplings(self) -> HyperfineCoupling:
        raise NotImplementedError


# TODO type hints
def read_openrsp_tensor(filename):
    """Read OpenRSP tensor file."""
    rsp_tensor = {}
    with open(f'{filename}.rsp_tensor') as f:
        if f.readline().strip() != 'VERSION':
            raise Exception('LSDalton / OpenRSP file is incomplete.')
        rsp_tensor['version'] = int(f.readline())
        if f.readline().strip() != 'NUM_PROPERTIES':
            raise Exception('LSDalton / OpenRSP file is incomplete.')
        num_properties = int(f.readline())
        rsp_tensor['num_properties'] = num_properties
        rsp_tensor['properties'] = []
        for i in range(num_properties):
            rsp_tensor['properties'].append({})
            if f.readline().strip() != 'NEW_PROPERTY':
                raise Exception('LSDalton / OpenRSP file is incomplete.')
            if f.readline().strip() != 'ORDER':
                raise Exception('LSDalton / OpenRSP file is incomplete.')
            order = int(f.readline())
            rsp_tensor['properties'][i].update({'order': order})
            if f.readline().strip() != 'NUM_FREQ_CFGS':
                raise Exception('LSDalton / OpenRSP file is incomplete.')
            num_freq_cfgs = int(f.readline())
            rsp_tensor['properties'][i].update({'num_freq_cfgs': num_freq_cfgs})
            if f.readline().strip() != 'OPERATORS':
                raise Exception('LSDalton / OpenRSP file is incomplete.')
            rsp_tensor['properties'][i].update({'operators': []})
            for j in range(order):
                rsp_tensor['properties'][i]['operators'].append(f.readline().strip())
            if f.readline().strip() != 'NUM_COMPONENTS':
                raise Exception('LSDalton / OpenRSP file is incomplete.')
            rsp_tensor['properties'][i].update({'num_components': []})
            for j in range(order):
                rsp_tensor['properties'][i]['num_components'].append(int(f.readline()))
            if f.readline().strip() != 'FREQUENCIES':
                raise Exception('LSDalton / OpenRSP file is incomplete.')
            rsp_tensor['properties'][i].update({'frequencies': []})
            for j in range(num_freq_cfgs):
                if f.readline().strip() != 'CONFIGURATION':
                    raise Exception('LSDalton / OpenRSP file is incomplete.')
                rsp_tensor['properties'][i]['frequencies'].append([])
                for k in range(order):
                    rsp_tensor['properties'][i]['frequencies'][j].append(float(f.readline()))
            if f.readline().strip() != 'VALUES':
                raise Exception('LSDalton / OpenRSP file is incomplete.')
            shape = rsp_tensor['properties'][i]['num_components']
            rsp_tensor['properties'][i].update({'values': []})
            max_loop = int(np.prod(rsp_tensor['properties'][i]['num_components']))
            for j in range(num_freq_cfgs):
                if f.readline().strip() != 'CONFIGURATION':
                    raise Exception('LSDalton / OpenRSP file is incomplete.')
                rsp_tensor['properties'][i]['values'].append(np.zeros(shape=shape, dtype=np.float64))
                for _ in range(max_loop):
                    indexes = tuple([int(index) - 1 for index in f.readline().split()])
                    rsp_tensor['properties'][i]['values'][j][indexes] = float(f.readline())
                    if np.prod([index + 1 for index in indexes]) == max_loop:
                        break
    return rsp_tensor
