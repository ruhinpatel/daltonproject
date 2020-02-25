"""Interface to the LSDalton program that sets up and runs calculations through subprocess."""
#  Copyright (C)  The Dalton Project developers.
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
import os
import subprocess as sp
import warnings

from qcelemental import periodictable

from ..basis import Basis, get_atom_basis
from ..molecule import Molecule
from ..property import Property
from ..qcmethod import QCMethod
from ..qcprogram import QCProgram
from .postprocess import LSDaltonPostProcess


class LSDaltonProgram(QCProgram):
    """Implements LSDalton compute method."""

    @staticmethod
    def compute(molecule: Molecule,
                basis: Basis,
                qc_method: QCMethod,
                properties: Property,
                filename: str = None,
                force_rerun: bool = False) -> LSDaltonPostProcess:
        """Run calculation with specified options.

        Args:
            molecule: Molecule object.
            basis: Basis object.
            qc_method: QCMethod object.
            properties: Property object.
            filename: User specified filename. If not specified a name will be generated as a hash of the input files.
            force_rerun: Force the program to rerun the calculation even if the output files already exist.

        Returns:
            Output filename without extension.
        """
        try:
            result = sp.run(['lsdalton', '--version'], stdout=sp.PIPE, stderr=sp.PIPE)
            result.check_returncode()
        except FileNotFoundError:
            raise FileNotFoundError('lsdalton script not found in the PATH environment variable. To use LSDalton '
                                    'please add a valid LSDalton build or install directory to your PATH variable.')
        except sp.CalledProcessError:
            # TODO this is a workaround until the dalton script implements "--version"
            pass
        # lsdalton_version = result.stdout.decode('utf-8')
        if not isinstance(molecule, Molecule):
            raise TypeError('molecule must be an instance of the Molecule class')
        if not isinstance(basis, Basis):
            raise TypeError('basis must be an instance of the Basis class')
        if not isinstance(qc_method, QCMethod):
            raise TypeError('qc_method must be a instance of the QCMethod class')
        if not isinstance(properties, Property):
            raise TypeError('properties must be an instance of the Property class')
        # create a filename as a hash based on the content of the input files.
        if filename is None:
            dal_input = lsdalton_input(qc_method, properties)
            mol_input = molecule_input(molecule, basis)
            string_to_hash = dal_input + mol_input
            hash_object = hashlib.sha1(string_to_hash.encode('utf-8'))
            filename = hash_object.hexdigest()
        file_exist = False
        if os.path.isfile(f'{filename}.out') and os.path.isfile(f'{filename}.tar.gz'):
            file_exist = True
        if file_exist and not force_rerun:
            warnings.warn('output files already exist and will be reused.')
        if force_rerun or not file_exist:
            write_molecule_input(molecule, basis, filename)
            write_lsdalton_input(qc_method, properties, filename)
            command = [
                'lsdalton',
                '-nobackup',
                '-mol',
                f'{filename}.mol',
                '-dal',
                f'{filename}.dal',
                '-o',
                f'{filename}.out',
            ]
            get_files = []
            if 'geometry_optimization' in properties.settings.keys():
                get_files.append('molecule_out.xyz')
            if 'OPENRSP' in lsdalton_input(qc_method, properties):
                get_files.append('rsp_tensor')
            command.extend(['-get', ' '.join(get_files)])
            result = sp.run(command, stdout=sp.PIPE, stderr=sp.PIPE)
            result.check_returncode()
        return LSDaltonPostProcess(filename)


def molecule_input(molecule: Molecule, basis: Basis) -> str:
    """Generate LSDalton molecule file input as a string.

    Args:
      molecule: Molecule object.
      basis: Basis object.
    """
    atom_bases = get_atom_basis(basis.basis, molecule.num_atoms, molecule.labels)
    # auxiliary RI basis used for density-fitting/RI
    if basis.ri:
        ri_bases = get_atom_basis(basis.ri, molecule.num_atoms, molecule.labels)
    else:
        ri_bases = [''] * molecule.num_atoms
    # auxiliary ADMM basis used for ADMM
    if basis.admm:
        admm_bases = get_atom_basis(basis.admm, molecule.num_atoms, molecule.labels)
    else:
        admm_bases = [''] * molecule.num_atoms
    atom_types = 0
    coordinate_groups = []
    coordinate_group = []
    element_group = []
    basis_group = []
    ri_basis_group = []
    admm_basis_group = []
    previous_element = None
    previous_basis = None
    for element, coordinate, atom_basis, ri_basis, admm_basis in zip(molecule.elements, molecule.coordinates,
                                                                     atom_bases, ri_bases, admm_bases):
        if element != previous_element or atom_basis != previous_basis:
            coordinate_group = [coordinate]
            coordinate_groups.append(coordinate_group)
            element_group.append(element)
            basis_group.append(atom_basis)
            ri_basis_group.append(ri_basis)
            admm_basis_group.append(admm_basis)
            atom_types += 1
        else:
            coordinate_group.append(coordinate)
        previous_element = element
        previous_basis = atom_basis
    mol_input = 'ATOMBASIS\n'
    mol_input += 'Generated by Dalton Project\n'
    mol_input += '\n'
    mol_input += f'Atomtypes={atom_types} Charge={molecule.charge} Angstrom\n'
    for atom_basis, ri_basis, admm_basis, element, coordinate_group in zip(basis_group, ri_basis_group,
                                                                           admm_basis_group, element_group,
                                                                           coordinate_groups):
        mol_input += f'Charge={periodictable.to_atomic_number(element):.1f} Atoms={len(coordinate_group)} Basis={atom_basis}'
        if ri_basis:
            mol_input += f' Aux={ri_basis}'
        if admm_basis:
            mol_input += f' ADMM={admm_basis}'
        mol_input += '\n'
        for coordinate in coordinate_group:
            mol_input += f'{element:2} {coordinate[0]:12.6f} {coordinate[1]:12.6f} {coordinate[2]:12.6f}\n'
    return mol_input


def write_molecule_input(molecule: Molecule, basis: Basis, filename: str) -> None:
    """Write LSDalton molecule input to file.

    The string for the file is generated in molecule_input, this is to ease
    testing of correct Dalton input generation.

    Args:
        molecule: Molecule object.
        basis: Basis object.
        filename: Name of LSDalton molecule file without file extension.
    """
    with open(f'{filename}.mol', 'w') as mol_file:
        mol_file.write(molecule_input(molecule, basis))


def lsdalton_input(qc_method: QCMethod, properties: Property) -> str:
    """Function for generating LSDalton input as a string.

    Args:
        qc_method: QCMethod object.
        properties: Property object.

    Returns:
        String of LSDalton input.
    """
    # **GENERAL
    dal_input = '**GENERAL\n'
    dal_input += '.NOGCBASIS\n'
    dal_input += '.TIME\n'
    # The functional library can either be XCFUN or PSFUN. Defaults to PSFUN
    funlib = ''
    if 'funlib' in qc_method.settings:
        if qc_method.settings['funlib'] == 'xcfun':
            dal_input += '.XCFUN\n'
    if 'funlib' == '':
        funlib = '.PSFUN\n'
    dal_input += funlib

    # **WAVE FUNCTION
    wave_function = '**WAVE FUNCTION\n'
    # Defaults to VanLenthe optimization
    densopt = '*DENSOPT\n.VanLenthe\n'
    if qc_method.settings['qc_method'] == 'HF':
        wave_function += '.HF\n'
    elif qc_method.settings['qc_method'] == 'DFT':
        wave_function += '.DFT\n'
        wave_function += f"{qc_method.settings['xc_functional']}\n"
    if 'geometry_optimization' in properties.settings.keys():
        # *DENSOPT
        if densopt == '':
            densopt += '*DENSOPT\n'
        densopt += '.RESTART\n'
    dal_input += wave_function + densopt

    # **INTEGRALS
    integrals = ''
    if 'coulomb' in qc_method.settings:
        if qc_method.settings['coulomb'] == 'dfJ':
            if integrals == '':
                integrals += '**INTEGRALS\n'
            integrals += '.DENSFIT\n'
    if 'exchange' in qc_method.settings:
        if qc_method.settings['exchange'] == 'admm':
            if integrals == '':
                integrals += '**INTEGRALS\n'
            integrals += '.ADMM\n'
    dipgrad = False
    polgrad = False
    if 'dipole_gradient' in properties.settings.keys():
        dipgrad = True
    if 'polarizability_gradient' in properties.settings.keys():
        polgrad = True
    if dipgrad or polgrad:
        if integrals == '':
            integrals += '**INTEGRALS\n'
        integrals += '.NOFAMILY\n'
    dal_input += integrals

    # **RESPONS
    response = ''
    molgra = ''
    tpa = ''
    if 'gradient' in properties.settings.keys():
        if response == '':
            response += '**RESPONS\n'
        molgra += '*MOLGRA\n'
    if 'excitation_energy' in properties.settings.keys():
        if response == '':
            response += '**RESPONS\n'
        response += '.NEXCIT\n'
        if len(properties.settings['excitation_energy']) == 1:
            response += f"{' '.join(map(str, properties.settings['excitation_energy']))}\n"
        else:
            raise ValueError('LSDalton does not support molecular symmetry. Number of states must be an integer.')
    if 'two_photon_absorption' in properties.settings.keys():
        raise Exception('two-photon absorption not available for LSDalton')
    # TODO
    # JMHO this should be checked again
    #       Simen: LSDalton took 15-20 times longer for a TPA calculation og LiH in STO-3G basis
    #              and results seemed wrong compared to Dalton. Perhaps we should
    #              rather try TPA with OpenRSP
    #       if response == "":
    #           response += "**RESPONS\n"
    #       if "excitation_energy" not in properties.settings.keys():
    #            response += ".NEXCIT\n"
    #            response += "5\n"
    #       tpa += "*TPA\n"
    #       For LSDalton this additionally requires a list of excited states to consider, eg. NEXCIT=4
    #       EXSTATES=3, then it should be [1,2,3] for the first 3 states
    #       tpa += ".EXSTATES\n"
    #       tpa += f"{properties.settings['two_photon_absorption']}\n"
    dal_input += response + tpa

    # **OPTIMIZE
    geometry_optimize = ''
    if 'geometry_optimization' in properties.settings.keys():
        geometry_optimize = '**OPTIMIZE\n'
        # Turns off HOBIT back-transformation, which fails for linear molecules.
        geometry_optimize += '.NOHOPE\n'
    dal_input += geometry_optimize

    # **OPENRSP
    openrsp = ''
    hessian = ''
    dipgrad_str = ''
    polarizabilitygrad_str = ''
    if dipgrad or polgrad:
        if openrsp == '':
            openrsp += '**OPENRSP\n'
            openrsp += '*RESPONSE FUNCTION\n'
        if hessian == '':
            hessian += '$PROPERTY\n'
            hessian += '.PERTURBATION\n'
            hessian += '2\n'
            hessian += 'GEO\n'
            hessian += 'GEO\n'
            hessian += '.KN-RULE\n'
            hessian += '0\n'
    if dipgrad:
        dipgrad_str += '$PROPERTY\n'
        dipgrad_str += '.PERTURBATION\n'
        dipgrad_str += '2\n'
        dipgrad_str += 'GEO\n'
        dipgrad_str += 'EL\n'
        dipgrad_str += '.KN-RULE\n'
        dipgrad_str += '0\n'
    if polgrad:
        polarizability_gradient_frequencies = properties.settings['polarizability_gradient_frequencies']
        polarizabilitygrad_str += '$PROPERTY\n'
        polarizabilitygrad_str += '.PERTURBATION\n'
        polarizabilitygrad_str += '3\n'
        polarizabilitygrad_str += 'GEO\n'
        polarizabilitygrad_str += 'EL\n'
        polarizabilitygrad_str += 'EL\n'
        polarizabilitygrad_str += '.FREQUENCY\n'
        polarizabilitygrad_str += str(len(polarizability_gradient_frequencies)) + '\n'
        for i in range(len(polarizability_gradient_frequencies)):
            polarizabilitygrad_str += str(polarizability_gradient_frequencies[i]) + '\n'
        polarizabilitygrad_str += '.KN-RULE\n'
        polarizabilitygrad_str += '0\n'
    dal_input += openrsp + hessian + dipgrad_str + polarizabilitygrad_str

    # *END OF INPUT
    dal_input += '*END OF INPUT\n'
    return dal_input


def write_lsdalton_input(qc_method: QCMethod, properties: Property, filename: str) -> None:
    """Write LSDalton input to file.

    The string for the file is generated in dalton_input, this is to ease
    testing of correct Dalton input generation.

    Args:
      qc_method: Class object for QC method.
      properties: Class object for properties.
      filename: Name of LSDalton input file without the file extension.
    """
    with open(f'{filename}.dal', 'w') as dal_file:
        dal_file.write(lsdalton_input(qc_method, properties))
