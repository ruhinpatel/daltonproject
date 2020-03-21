"""Interface to the Dalton program that sets up and runs calculations through subprocess."""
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
import shutil
import warnings
from collections import defaultdict, namedtuple
from typing import Dict, List, Tuple, Union

import numpy as np
from parse import parse
from qcelemental import periodictable

from ..basis import Basis, get_atom_basis
from ..molecule import Molecule
from ..program import Program, run, unique_filename
from ..property import Property
from ..qcmethod import QCMethod
from ..symmetry import SUPERGROUPS
from .output_parser import OutputParser


class Dalton(Program):
    """Implements Dalton compute method."""

    @staticmethod
    def compute(molecule: Molecule,
                basis: Basis,
                qc_method: QCMethod,
                properties: Property,
                filename: str = None,
                force_rerun: bool = False) -> OutputParser:
        """Run calculation with specified options.

        Args:
            molecule: Molecule object.
            basis: Basis object.
            qc_method: QCMethod object.
            properties: Property object.
            filename: User specified filename. If not specified a name will be generated as a hash of the input files.
            force_rerun: Force the program to rerun the calculation even if the output files already exist.

        Returns:
            OutputParser object.
        """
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
            dal_input = dalton_input(qc_method, properties)
            mol_input = molecule_input(molecule, basis)
            filename = unique_filename([dal_input, mol_input])
        file_exist = False
        if os.path.isfile(f'{filename}.out') and os.path.isfile(f'{filename}.tar.gz'):
            file_exist = True
        if file_exist and not force_rerun:
            warnings.warn('output files already exist and will be reused.')
        if force_rerun or not file_exist:
            if shutil.which(cmd='dalton') is None:
                raise FileNotFoundError('dalton script was not found or is not executable.')
            write_molecule_input(molecule, basis, filename)
            basis.write()
            write_dalton_input(qc_method, properties, filename)
            command = [
                'dalton',
                '-nobackup',
                '-mol',
                f'{filename}.mol',
                '-dal',
                f'{filename}.dal',
                '-o',
                f'{filename}.out',
            ]
            stdout, stderr, return_code = run(command)
            if return_code != 0:
                error_output = stderr.split('\n')
                for line in error_output:
                    if 'Reason' in line:
                        error_message = parse('Reason: {}.', line)
                        break
                else:
                    error_message = stderr
                raise Exception(f'Dalton exited with non-zero return code. Error message:\n{error_message}')
        return OutputParser(filename)


def molecule_input(molecule: Molecule, basis: Basis) -> str:
    """Generate Dalton molecule file input as a string.

    Args:
      molecule: Molecule object.
      basis: Basis object.
    """
    atom_bases = get_atom_basis(basis.basis, molecule.num_atoms, molecule.labels)
    if molecule.point_group in SUPERGROUPS['C1']:
        mol_input = molecule_input_nosymmetry(molecule, atom_bases)
    else:
        mol_input = molecule_input_symmetry(molecule, atom_bases)
    return mol_input


def molecule_input_nosymmetry(molecule: Molecule, atom_bases: List[str]) -> str:
    """Generate Dalton molecule input without using molecular symmetry.

    Args:
        molecule: Molecule class object.
        atom_bases: Basis sets used for the different atoms.

    Returns:
        String that contains Dalton molecule input.
    """
    atom_types = 0
    coordinate_groups = []
    coordinate_group = []
    element_group = []
    basis_group = []
    previous_element = None
    previous_basis = None
    for element, coordinate, atom_basis in zip(molecule.elements, molecule.coordinates, atom_bases):
        if element != previous_element or atom_basis != previous_basis:
            coordinate_group = [coordinate]
            coordinate_groups.append(coordinate_group)
            element_group.append(element)
            basis_group.append(atom_basis)
            atom_types += 1
        else:
            coordinate_group.append(coordinate)
        previous_element = element
        previous_basis = atom_basis
    mol_input = 'ATOMBASIS\n'
    mol_input += 'Generated by Dalton Project\n'
    mol_input += '\n'
    mol_input += f'Atomtypes={atom_types} Charge={molecule.charge} Nosymmetry Angstrom\n'
    for basis, element, coordinate_group in zip(basis_group, element_group, coordinate_groups):
        mol_input += f'Charge={periodictable.to_atomic_number(element):.1f} Atoms={len(coordinate_group)}' \
                     f' Basis={basis}\n'
        for coordinate in coordinate_group:
            mol_input += f'{element:2} {coordinate[0]:12.6f} {coordinate[1]:12.6f} {coordinate[2]:12.6f}\n'
    return mol_input


def molecule_input_symmetry(molecule: Molecule, atom_bases: List[str]) -> str:
    """Generate Dalton molecule input using molecular symmetry.

    Args:
        molecule: Molecule class object.
        atom_bases: Basis sets used for the different atoms.

    Returns:
        String that contains Dalton molecule input.
    """
    if molecule.point_group in SUPERGROUPS['Cs']:
        xyz1, xyz2, xyz3 = np.array([1, 1, -1]), np.array([1, 1, 1]), np.array([1, 1, 1])
        generator = 'Generators=1 Z'
    elif molecule.point_group in SUPERGROUPS['C3v']:
        xyz1, xyz2, xyz3 = np.array([-1, 1, 1]), np.array([1, 1, 1]), np.array([1, 1, 1])
        generator = 'Generators=1 X'
    elif molecule.point_group in SUPERGROUPS['C2']:
        xyz1, xyz2, xyz3 = np.array([-1, -1, 1]), np.array([1, 1, 1]), np.array([1, 1, 1])
        generator = 'Generators=1 XY'
    elif molecule.point_group in SUPERGROUPS['D3']:
        xyz1, xyz2, xyz3 = np.array([1, -1, -1]), np.array([1, 1, 1]), np.array([1, 1, 1])
        generator = 'Generators=1 YZ'
    elif molecule.point_group in SUPERGROUPS['Ci']:
        generator = 'Generators=1 XYZ'
        xyz1, xyz2, xyz3 = np.array([-1, -1, -1]), np.array([1, 1, 1]), np.array([1, 1, 1])
    elif molecule.point_group in SUPERGROUPS['C2v']:
        xyz1, xyz2, xyz3 = np.array([-1, 1, 1]), np.array([1, -1, 1]), np.array([1, 1, 1])
        generator = 'Generators=2 X Y'
    elif molecule.point_group in SUPERGROUPS['D3h']:
        xyz1, xyz2, xyz3 = np.array([1, 1, -1]), np.array([1, -1, 1]), np.array([1, 1, 1])
        generator = 'Generators=2 Z Y'
    elif molecule.point_group in SUPERGROUPS['C2h']:
        xyz1, xyz2, xyz3 = np.array([1, 1, -1]), np.array([-1, -1, 1]), np.array([1, 1, 1])
        generator = 'Generators=2 Z XY'
    elif molecule.point_group in SUPERGROUPS['D3d']:
        xyz1, xyz2, xyz3 = np.array([-1, 1, 1]), np.array([1, -1, -1]), np.array([1, 1, 1])
        generator = 'Generators=2 X YZ'
    elif molecule.point_group in SUPERGROUPS['D2']:
        xyz1, xyz2, xyz3 = np.array([-1, 1, -1]), np.array([1, -1, -1]), np.array([1, 1, 1])
        generator = 'Generators=2 XZ YZ'
    elif molecule.point_group in SUPERGROUPS['D2h']:
        xyz1, xyz2, xyz3 = np.array([-1, 1, 1]), np.array([1, -1, 1]), np.array([1, 1, -1])
        generator = 'Generators=3 X Y Z'
    else:
        raise Exception(f'Unknown point group: {molecule.point_group}')
    # It is required for the molecule to be oriented correctly in order to make a Dalton generator input.
    molecule.coordinates = molecule.symmetry.rotate_molecule_pseudo_convention()
    temp_coords = list(molecule.coordinates)
    temp_elements = list(molecule.elements)
    temp_basis = atom_bases
    unique_elements = []
    unique_coords = []
    unique_basis = []
    for _ in range(len(temp_elements)):
        coords = temp_coords[0]
        unique_elements.append(temp_elements[0])
        unique_coords.append(list(temp_coords[0]))
        unique_basis.append(temp_basis[0])
        for i in range(len(temp_elements) - 1, -1, -1):
            coords_arr = temp_coords[i]
            if np.all(np.abs(coords - coords_arr) < molecule.symmetry_threshold):
                temp_coords.pop(i)
                temp_elements.pop(i)
                temp_basis.pop(i)
            elif np.all(np.abs(xyz1*coords - coords_arr) < molecule.symmetry_threshold):
                temp_coords.pop(i)
                temp_elements.pop(i)
                temp_basis.pop(i)
            elif np.all(np.abs(xyz2*coords - coords_arr) < molecule.symmetry_threshold):
                temp_coords.pop(i)
                temp_elements.pop(i)
                temp_basis.pop(i)
            elif np.all(np.abs(xyz1*xyz2*coords - coords_arr) < molecule.symmetry_threshold):
                temp_coords.pop(i)
                temp_elements.pop(i)
                temp_basis.pop(i)
            elif np.all(np.abs(xyz3*coords - coords_arr) < molecule.symmetry_threshold):
                temp_coords.pop(i)
                temp_elements.pop(i)
                temp_basis.pop(i)
            elif np.all(np.abs(xyz1*xyz3*coords - coords_arr) < molecule.symmetry_threshold):
                temp_coords.pop(i)
                temp_elements.pop(i)
                temp_basis.pop(i)
            elif np.all(np.abs(xyz2*xyz3*coords - coords_arr) < molecule.symmetry_threshold):
                temp_coords.pop(i)
                temp_elements.pop(i)
                temp_basis.pop(i)
            elif np.all(np.abs(xyz1*xyz2*xyz3*coords - coords_arr) < molecule.symmetry_threshold):
                temp_coords.pop(i)
                temp_elements.pop(i)
                temp_basis.pop(i)
        if len(temp_elements) == 0:
            break
    unique_elements, unique_coords, unique_basis = zip(*sorted(zip(unique_elements, unique_coords, unique_basis)))
    atom_types = 0
    coordinate_groups = []
    coordinate_group = []
    element_group = []
    basis_group = []
    previous_element = None
    previous_basis = None
    for element, coordinate, atom_basis in zip(unique_elements, unique_coords, unique_basis):
        if element != previous_element or atom_basis != previous_basis:
            coordinate_group = [coordinate]
            coordinate_groups.append(coordinate_group)
            element_group.append(element)
            basis_group.append(atom_basis)
            atom_types += 1
        else:
            coordinate_group.append(coordinate)
        previous_element = element
        previous_basis = atom_basis
    mol_input = 'ATOMBASIS\n'
    mol_input += 'Generated by Dalton Project\n'
    mol_input += '\n'
    mol_input += f'Atomtypes={atom_types} Charge={molecule.charge} {generator} Angstrom\n'
    for basis, element, coordinate_group in zip(basis_group, element_group, coordinate_groups):
        mol_input += f'Charge={periodictable.to_atomic_number(element):.1f} Atoms={len(coordinate_group)}' \
                     f' Basis={basis}\n'
        for coordinate in coordinate_group:
            mol_input += f'{element:2} {coordinate[0]:12.6f} {coordinate[1]:12.6f} {coordinate[2]:12.6f}\n'
    return mol_input


def write_molecule_input(molecule: Molecule, basis: Basis, filename: str) -> None:
    """Write Dalton molecule input to file.

    The string for the file is generated in molecule_input, this is to ease
    testing of correct Dalton input generation.

    Args:
        molecule: Molecule object.
        basis: Basis object.
        filename: Name of Dalton molecule file without file extension.
    """
    with open(f'{filename}.mol', 'w') as mol_file:
        mol_file.write(molecule_input(molecule, basis))


def dalton_input(qc_method: QCMethod, properties: Property) -> str:
    """Generate Dalton input as a string.

    Args:
        qc_method: QCMethod object.
        properties: Property object.

    Returns:
        String of Dalton input.
    """

    def input_tree():
        """Create a recursive defaultdict structure.

        When accessing an unbound value, a nested dictionary is created,
        with the final value initialized to an empty defaultdict(input_tree).

        Returns:
            Recursive defaultdict.
        """
        return defaultdict(input_tree)

    sections = input_tree()

    # yapf: disable
    sections['**DALTON INPUT']['.DIRECT']
    if 'orbitals' in qc_method.settings:
        punched_orbitals, deleted_orbitals = punch_orbitals(qc_method.settings['orbitals'])
        sections['**MOLORB'] = punched_orbitals
    if qc_method.settings['qc_method'] == 'HF':
        sections['**WAVE FUNCTIONS']['.HF']
    elif qc_method.settings['qc_method'] == 'DFT':
        sections['**WAVE FUNCTIONS']['.DFT'] = qc_method.settings['xc_functional']
        if 'exact_exchange' in qc_method.settings:
            raise NotImplementedError('Exact exchange cannot be changed for Dalton through Dalton Project')
    elif qc_method.settings['qc_method'] == 'MP2':
        sections['**WAVE FUNCTIONS']['.HF']
        sections['**WAVE FUNCTIONS']['.MP2']
    if qc_method.settings['qc_method'][:2] == 'CC':
        sections['**WAVE FUNCTIONS']['.CC']
        sections['**WAVE FUNCTIONS']['*CC INPUT'][f'.{qc_method.settings["qc_method"]}']
        sections['**WAVE FUNCTIONS']['*CC INPUT']['.MAXRED'] = 300
    elif qc_method.settings['qc_method'] == 'CASSCF':
        if 'orbitals' not in qc_method.settings:
            raise AttributeError('No orbitals were supplied for the CAS calculation.')
        sections['**WAVE FUNCTIONS']['.MCSCF']
        sections['**WAVE FUNCTIONS']['*CONFIGURATION INPUT']['.INACTIVE'] = qc_method.settings['num_inactive_orbitals']  # noqa: E501
        sections['**WAVE FUNCTIONS']['*CONFIGURATION INPUT']['.CAS SPACE'] = qc_method.settings['num_cas_orbitals']
        sections['**WAVE FUNCTIONS']['*CONFIGURATION INPUT']['.ELECTRONS'] = qc_method.settings['num_active_electrons']  # noqa: E501
        if 'state_number' in qc_method.settings:
            sections['**WAVE FUNCTIONS']['*OPTIMIZATION']['.STATE'] = qc_method.settings['state_number']
        else:
            sections['**WAVE FUNCTIONS']['*OPTIMIZATION']['.STATE'] = '1'
        if 'state_symmetry' in qc_method.settings:
            sections['**WAVE FUNCTIONS']['*CONFIGURATION INPUT']['.SYMMETRY'] = qc_method.settings['state_symmetry']
        else:
            sections['**WAVE FUNCTIONS']['*CONFIGURATION INPUT']['.SYMMETRY'] = '1'
        sections['**WAVE FUNCTIONS']['*OPTIMIZATION']['.MAX MACRO ITERATIONS'] = '100'
        sections['**WAVE FUNCTIONS']['*OPTIMIZATION']['.MAX MICRO ITERATIONS'] = '100'
    elif qc_method.settings['qc_method'] == 'HFSRDFT':
        sections['**INTEGRALS']['*TWOINT']['.DOSRINTEGRALS']
        sections['**INTEGRALS']['*TWOINT']['.ERF'] = qc_method.settings['range_separation_parameter']
        sections['**WAVE FUNCTIONS']['.HFSRDFT']
        sections['**WAVE FUNCTIONS']['.SRFUN'] = qc_method.settings['xc_functional']
        if 'exact_exchange' in qc_method.settings:
            sections['**WAVE FUNCTIONS']['.HFXFAC'] = qc_method.settings['exact_exchange']
    elif qc_method.settings['qc_method'] == 'MP2SRDFT':
        sections['**INTEGRALS']['*TWOINT']['.DOSRINTEGRALS']
        sections['**INTEGRALS']['*TWOINT']['.ERF'] = qc_method.settings['range_separation_parameter']
        sections['**WAVE FUNCTIONS']['.HFSRDFT']
        sections['**WAVE FUNCTIONS']['.MP2']
        sections['**WAVE FUNCTIONS']['.SRFUN'] = qc_method.settings['xc_functional']
        if 'exact_exchange' in qc_method.settings:
            sections['**WAVE FUNCTIONS']['.HFXFAC'] = qc_method.settings['exact_exchange']
    elif qc_method.settings['qc_method'] == 'CASSRDFT':
        if 'orbitals' not in qc_method.settings:
            raise AttributeError('No orbitals were supplied for the CAS calculation.')
        sections['**INTEGRALS']['*TWOINT']['.DOSRINTEGRALS']
        sections['**INTEGRALS']['*TWOINT']['.ERF'] = qc_method.settings['range_separation_parameter']
        sections['**WAVE FUNCTIONS']['.MCSRDFT']
        sections['**WAVE FUNCTIONS']['.SRFUN'] = qc_method.settings['xc_functional']
        if 'exact_exchange' in qc_method.settings:
            sections['**WAVE FUNCTIONS']['.HFXFAC'] = qc_method.settings['exact_exchange']
        sections['**WAVE FUNCTIONS']['*CONFIGURATION INPUT']['.INACTIVE'] = qc_method.settings['num_inactive_orbitals']  # noqa: E501
        sections['**WAVE FUNCTIONS']['*CONFIGURATION INPUT']['.CAS SPACE'] = qc_method.settings['num_cas_orbitals']
        sections['**WAVE FUNCTIONS']['*CONFIGURATION INPUT']['.ELECTRONS'] = qc_method.settings['num_active_electrons']  # noqa: E501
        if 'state_number' in qc_method.settings:
            sections['**WAVE FUNCTIONS']['*OPTIMIZATION']['.STATE'] = qc_method.settings['state_number']
        else:
            sections['**WAVE FUNCTIONS']['*OPTIMIZATION']['.STATE'] = 1
        if 'state_symmetry' in qc_method.settings:
            sections['**WAVE FUNCTIONS']['*CONFIGURATION INPUT']['.SYMMETRY'] = qc_method.settings['state_symmetry']
        else:
            sections['**WAVE FUNCTIONS']['*CONFIGURATION INPUT']['.SYMMETRY'] = 1
        sections['**WAVE FUNCTIONS']['*OPTIMIZATION']['.MAX MACRO ITERATIONS'] = 100
        sections['**WAVE FUNCTIONS']['*OPTIMIZATION']['.MAX MICRO ITERATIONS'] = 100
    if 'scf_threshold' in qc_method.settings:
        sections['**WAVE FUNCTIONS']['*SCF INPUT']['.THRESH'] = qc_method.settings['scf_threshold']
    if 'orbitals' in qc_method.settings:
        punched_orbitals, deleted_orbitals = punch_orbitals(qc_method.settings['orbitals'])
        sections['**WAVE FUNCTIONS']['*ORBITAL INPUT']['.MOSTART'] = 'FORM18'
        if np.sum(deleted_orbitals) != 0:
            sections['**WAVE FUNCTIONS']['*ORBITAL INPUT']['.DELETE'] = deleted_orbitals
        sections['**WAVE FUNCTIONS']['*ORBITAL INPUT']['.PUNCHINORBITALS']
    if 'energy' in properties.settings:
        sections['**DALTON INPUT']['.RUN WAVE FUNCTION']
    if 'dipole' in properties.settings:
        sections['**DALTON INPUT']['.RUN PROPERTIES']
        sections['**PROPERTIES']
    if 'polarizability' in properties.settings:
        sections['**DALTON INPUT']['.RUN RESPONSE']
        sections['**RESPONSE']['*LINEAR']['.DIPLEN']
    if 'first_hyperpolarizability' in properties.settings:
        sections['**DALTON INPUT']['.RUN RESPONSE']
        sections['**RESPONSE']['*QUADRATIC']['.DIPLEN']
    if 'gradients' in properties.settings:
        sections['**DALTON INPUT']['.RUN PROPERTIES']
        sections['**PROPERTIES']['.MOLGRA']
    if 'geometry_optimization' in properties.settings:
        sections['**DALTON INPUT']['.OPTIMIZE']
    if 'excitation_energies' in properties.settings and 'excitation_energies_tpa' not in properties.settings:
        if 'CC' in qc_method.settings['qc_method']:
            sections['**DALTON INPUT']['.RUN WAVE FUNCTION']
            sections['**INTEGRALS']['.DIPLEN']
            sections['**WAVE FUNCTIONS']['*CCEXCI']['.NCCEXC'] = properties.settings['excitation_energies']
            sections['**WAVE FUNCTIONS']['*CCOPA']['.DIPOLE']
            if 'cvseparation' in properties.settings:
                cvseparation = [[len(lst) for lst in properties.settings['cvseparation']]]
                cvseparation.extend(properties.settings['cvseparation'])
                cvs_lines = ''
                for line in cvseparation:
                    cvs_lines += f'{" ".join(map(str, line))}\n'
                sections['**WAVE FUNCTIONS']['*CCEXCI']['.CVSEPARATION'] = cvs_lines[:-1]
            if 'excitation_energies_triplet' in properties.settings and properties.settings['excitation_energies_triplet']:  # noqa: E501
                raise NotImplementedError('Triplet excitations are currently not supported for CC wave functions.')
        else:
            sections['**DALTON INPUT']['.RUN PROPERTIES']
            sections['**PROPERTIES']['.EXCITA']
            sections['**PROPERTIES']['*EXCITA']['.DIPSTR']
            sections['**PROPERTIES']['*EXCITA']['.NEXCIT'] = properties.settings['excitation_energies']
            if 'excitation_energies_triplet' in properties.settings and properties.settings['excitation_energies_triplet']:  # noqa: E501
                sections['**PROPERTIES']['*EXCITA']['.TRIPLET']
    if 'two_photon_absorption' in properties.settings:
        sections['**DALTON INPUT']['.RUN RESPONSE']
        sections['**RESPONSE']['*QUADRATIC']['.TWO-PHOTON']
        sections['**RESPONSE']['*QUADRATIC']['.ROOTS'] = properties.settings['two_photon_absorption']
        sections['**RESPONSE']['*QUADRATIC']['.ROOTS'] = properties.settings['two_photon_absorption']
    if 'hyperfine_couplings' in properties.settings:
        atoms = properties.settings['hyperfine_couplings']
        sections['**DALTON INPUT']['.RUN RESPONSE']
        sections['**INTEGRALS']['.FC']
        sections['**RESPONSE']['.TRPFLG']
        atoms_lines = ''
        for line in [[len(atoms)], atoms]:
            atoms_lines += f'{" ".join(map(str, line))}\n'
        sections['**RESPONSE']['*ESR']['.ATOMS'] = atoms_lines[:-1]
        sections['**RESPONSE']['*ESR']['.FCCALC']
    # Makes sure the orbital coefficients gets printed to the tar.gz
    sections['**WAVE FUNCTIONS']['*ORBITAL INPUT']['.PUNCHOUTORBITALS']
    sections['**END OF DALTON INPUT']
    # yapf: enable

    def parse_input_tree(section_tree: defaultdict, input_string: str = '') -> str:
        """Parse section tree and convert to Dalton input string

        Args:
            section_tree: A nested dict of dicts, which contains the activated
                dalton sections, subsections, keywords and values
            input_string: The string which becomes the final dalton input

        Returns:
            String of Dalton input.
        """
        # we need to make sure that ".OPTION" always comes before "*OPTION"
        # for example, someone could work first on *EXCITA, then decide to activate .ALPHA,
        # which could end up in the wrong place
        # sort keys such that "." comes before "*", otherwise leave them be.
        for key, value in sorted(section_tree.items(), key=lambda item: item[0][0], reverse=True):
            input_string += key + '\n'
            if isinstance(value, defaultdict):
                input_string = parse_input_tree(value, input_string)
            elif isinstance(value, list):
                input_string += f'{" ".join(map(str, value))}\n'
            else:
                input_string += f'{value}\n'
        return input_string

    dal_input = parse_input_tree(sections)
    return dal_input


def punch_orbitals(orbitals: Union[np.ndarray, Dict[int, np.ndarray]]) -> Tuple[str, List[int]]:
    """Write orbitals to the Dalton input file.

    Args:
        orbitals: Orbital coefficients to be included in the input file.

    Returns:
        Orbital coefficients formatted for the dal file, and string that tells
            if any orbitals are deleted.
    """
    if not isinstance(orbitals, dict):
        orbitals = {1: orbitals}
    orbitals_string = ''
    # delete_string has one element per symmetry.
    deleted_orbitals = [0] * len(orbitals)
    for symmetry, symmetry_orbitals in orbitals.items():
        if len(symmetry_orbitals) == 0:
            # Skip symmetries with zero orbitals.
            continue
        for i, symmetry_orbital in enumerate(np.transpose(symmetry_orbitals)):
            # Note transpose of coefficients because of the ordering of the orbitals in the dal file.
            if np.sum(np.abs(symmetry_orbital)) == 0:
                # An orbital is deleted if all the coefficients are zero.
                deleted_orbitals[symmetry - 1] += 1
            if i != 0:
                orbitals_string += '\n'
            for j, coefficient in enumerate(symmetry_orbital):
                if j != 0 and j % 4 == 0:
                    orbitals_string += '\n'
                if np.max(np.abs(symmetry_orbital)) < 100:
                    orbitals_string += f'{coefficient:18.14f}'
                elif np.max(np.abs(symmetry_orbital)) < 1000:
                    orbitals_string += f'{coefficient:18.13f}'
                elif np.max(np.abs(symmetry_orbital)) < 10000:
                    orbitals_string += f'{coefficient:18.12f}'
                elif np.max(np.abs(symmetry_orbital)) < 100000:
                    orbitals_string += f'{coefficient:18.11f}'
                elif np.max(np.abs(symmetry_orbital)) < 1000000:
                    orbitals_string += f'{coefficient:18.10f}'
                else:
                    raise ValueError('Orbital coefficient to large, orbitals from dal file will be broken.')
        orbitals_string += '\n'
    # Remove last newline.
    orbitals_string = orbitals_string[:-1]
    output = namedtuple('Orbitals', ['str_of_orbitals', 'num_deleted_orbitals'])
    return output(orbitals_string, deleted_orbitals)


def write_dalton_input(qc_method: QCMethod, properties: Property, filename: str) -> None:
    """Write Dalton input to file.

    The string for the file is generated in dalton_input, this is to ease
    testing of correct Dalton input generation.

    Args:
      qc_method: QCMethod object.
      properties: Property object.
      filename: Name of Dalton input file without the file extension.
    """
    with open(f'{filename}.dal', 'w') as dal_file:
        dal_file.write(dalton_input(qc_method, properties))
