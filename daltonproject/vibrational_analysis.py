import os
from typing import NamedTuple, Optional

import numpy as np
from qcelemental import PhysicalConstantsContext
from spectroscpy import get_ir_intensities, get_raman_intensities, get_vib_harm_freqs_and_eigvecs

from .basis import Basis
from .lsdalton.program import molecule_input
from .molecule import Molecule
from .program import PolarizabilityGradient, unique_filename

__all__ = ('VibrationalAnalysis', 'vibrational_analysis')

constants = PhysicalConstantsContext('CODATA2018')


class VibrationalAnalysis(NamedTuple):
    frequencies: np.ndarray
    ir_intensities: Optional[np.ndarray] = None
    raman_intensities: Optional[np.ndarray] = None
    # TODO check exactly which one it is
    cartesian_displacements: Optional[np.ndarray] = None


def vibrational_analysis(molecule: Molecule,
                         hessian: np.ndarray,
                         dipole_gradient: Optional[np.ndarray] = None,
                         polarizability_gradient: Optional[PolarizabilityGradient] = None) -> VibrationalAnalysis:
    """Perform vibrational analysis.

    Args:
        molecule: Molecule object.
        hessian: Second derivatives with respect to nuclear displacements in
            Cartesian coordinates.
        dipole_gradient: Gradient of the dipole moment with respect to nuclear
            displacements in Cartesian coordinates.
        polarizability_gradient: Gradient of the polarizability with respect to
            nuclear displacements in Cartesian coordinates.

    Returns:
        Harmonic vibrational frequencies (cm^-1). Optionally, IR intensities (km/mol), Raman intensities
        (C^4*s^3/(J*m^2*kg)), and transformation matrix.
    """
    # TODO fix spectroscpy so it does not require a mol file as input (should be coordinates, elements, and masses)
    filename = unique_filename(['666'])
    with open(f'{filename}.mol', 'w') as f:
        f.write(molecule_input(molecule, Basis('dummy')))
    energies, transformation_matrix, _ = get_vib_harm_freqs_and_eigvecs(fname_mol=f'{filename}.mol',
                                                                        hess=hessian,
                                                                        outproj=True,
                                                                        print_level=0)
    os.remove(f'{filename}.mol')
    frequencies = energies * constants.hartree2J * 1.0e-2 / (constants.h * constants.c)
    ir_intensities = None
    if dipole_gradient is not None:
        ir_intensities = compute_ir_intensities(dipole_gradient, transformation_matrix)
    raman_intensities = None
    if polarizability_gradient is not None:
        raman_intensities = compute_raman_intensities(polarizability_gradient, transformation_matrix, energies)
    return VibrationalAnalysis(frequencies=frequencies,
                               ir_intensities=ir_intensities,
                               raman_intensities=raman_intensities,
                               cartesian_displacements=transformation_matrix)


def compute_ir_intensities(dipole_gradient: np.ndarray,
                           transformation_matrix: np.ndarray,
                           linear: bool = False) -> np.ndarray:
    """Compute infrared molar attenuation coefficient (Napierian) in km/mol.

    Args:
        dipole_gradient: Gradient of the dipole moment with respect to nuclear
            displacements in Cartesian coordinates.
        transformation_matrix: Transformation matrix to convert from Cartesian
            to normal coordinates.
        linear: Is molecule linear?

    Returns:
        IR intensities in km/mol.
    """
    normal_dipole_gradient = transformation_matrix.T @ dipole_gradient
    if linear:
        normal_dipole_gradient = normal_dipole_gradient[:-5]
    else:
        normal_dipole_gradient = normal_dipole_gradient[:-6]
    normal_dipole_gradient.reshape(np.prod(normal_dipole_gradient.shape))
    ir_intensities, *_ = get_ir_intensities(specifications=['IR: NIMAC, km/mol'],
                                            dipole_gradient=normal_dipole_gradient,
                                            print_level=0)
    return np.array(ir_intensities)


def compute_raman_intensities(polarizability_gradient: PolarizabilityGradient,
                              transformation_matrix: np.ndarray,
                              energies: np.ndarray,
                              linear: bool = False) -> np.ndarray:
    """Compute Raman scattering cross-section in C^4 * s^3 / (J * m^2 * kg).

    Args:
        polarizability_gradient: Gradient of the polarizability with respect to
            nuclear displacements in Cartesian coordinates.
        transformation_matrix: Transformation matrix to convert from Cartesian
            to normal coordinates.
        energies: Vibrational energies in Hartree.
        linear: Is molecule linear?

    Returns:
        Raman intensities in C^4 * s^3 / (J * m^2 * kg).
    """
    normal_polar_gradient = np.zeros(polarizability_gradient.array.shape)
    for i in range(3):
        normal_polar_gradient[:, :, i] = transformation_matrix.T @ polarizability_gradient.array[:, :, i]
    if linear:
        normal_polar_gradient = normal_polar_gradient[:-5, :, :]
    else:
        normal_polar_gradient = normal_polar_gradient[:-6, :, :]
    raman_intensities = get_raman_intensities(specifications=['Raman: SCS 45+7, SI arb units'],
                                              au_incident_vibration_energy=polarizability_gradient.frequencies[1],
                                              au_polarizability_gradients=normal_polar_gradient,
                                              au_vibrational_energies=energies,
                                              print_level=0,
                                              temperature=298)
    return np.array(raman_intensities)
