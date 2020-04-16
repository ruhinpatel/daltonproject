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

import os
import socket
import tempfile
from abc import ABC, abstractmethod
from typing import Dict, List, NamedTuple, Optional, Union

import numpy as np
import psutil

from .basis import Basis
from .molecule import Molecule
from .property import Property
from .qcmethod import QCMethod
from .utilities import num_numa_nodes, run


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


class ComputeSettings:
    """Compute settings to be used by Program.compute() implementations.

    The settings can be given as arguments during initialization. Defaults are
    used for any missing argument(s).
    """

    def __init__(self,
                 work_dir: Optional[str] = None,
                 scratch_dir: Optional[str] = None,
                 mpi_num_procs: Optional[int] = None,
                 omp_num_threads: Optional[int] = None,
                 memory: Optional[int] = None,
                 nodelist: Optional[List[str]] = None) -> None:
        """Initialize ComputeSettings.

        Args:
            work_dir: Work directory in which the input and output files are
                written. Default is to use current working directory.
            scratch_dir: Scratch directory used by the programs for temporary
                storage. Default is to first check DALTON_TMPDIR, then SCRATCH,
                and lastly use the system's temporary directory returned by the
                tempfile module.
            mpi_num_procs: Number of MPI processes to use for a single compute
                job. Defaults to the value of SLURM_NTASKS (if defined) or to
                one MPI process per NUMA node.
            omp_num_threads: Number of OpenMP threads per process. Defaults to
                the value of OMP_NUM_THREADS, SLURM_CPUS_PER_TASK, or the
                number of physical cores divided by the number of MPI
                processes.
            memory: Total amount of memory in MB to use for a single job.
                Defaults to all available memory minus 200 MB used for
                overhead.
            nodelist: List of available nodes. Only used for task farming,
                i.e., for running several jobs concurrently. Defaults to nodes
                defined by PBS/Torque or SLURM schedulers or the current host.
        """
        self._work_dir: str
        self._scratch_dir: str
        self._mpi_num_procs: int
        self._omp_num_threads: int
        self._memory: int
        self._nodelist: List[str]
        if work_dir is None:
            work_dir = os.getcwd()
        self.work_dir = work_dir
        if scratch_dir is None:
            if 'DALTON_TMPDIR' in os.environ:
                scratch_dir = os.environ['DALTON_TMPDIR']
            elif 'SCRATCH' in os.environ:
                scratch_dir = os.environ['SCRATCH']
            else:
                scratch_dir = tempfile.gettempdir()
        self.scratch_dir = scratch_dir
        if mpi_num_procs is None:
            if 'SLURM_NTASKS' in os.environ:
                mpi_num_procs = int(os.environ['SLURM_NTASKS'])
            else:
                mpi_num_procs = num_numa_nodes()
        self.mpi_num_procs = mpi_num_procs
        if omp_num_threads is None:
            if 'OMP_NUM_THREADS' in os.environ:
                omp_num_threads = int(os.environ['OMP_NUM_THREADS'])
            elif 'SLURM_CPUS_PER_TASK' in os.environ:
                omp_num_threads = int(os.environ['SLURM_CPUS_PER_TASK'])
            else:
                omp_num_threads = psutil.cpu_count(logical=False) // self.mpi_num_procs
        self.omp_num_threads = omp_num_threads
        if memory is None:
            # Get available memory in bytes, convert to megabytes, and subtract 200 MB to allow overhead.
            memory = psutil.virtual_memory().available // 1e6 - 200
        self.memory = memory
        if nodelist is None:
            if 'PBS_NODEFILE' in os.environ:
                with open(os.environ['PBS_NODEFILE']) as node_file:
                    nodelist = node_file.read().splitlines()
            elif 'SLURM_NODELIST' in os.environ:
                command = f'scontrol show hostname {os.environ["SLURM_NODELIST"]}'
                stdout, stderr, return_code = run(command.split())
                if return_code != 0:
                    raise Exception(f'Error fetching nodelist from Slurm. Error message:\n{stderr}')
                nodelist = stdout.split()
            else:
                nodelist = [socket.gethostname()]
        self.nodelist = nodelist

    def __repr__(self):
        repr_str = f'ComputeSettings(work_dir={self.work_dir},' \
                   f' scratch_dir={self.scratch_dir},' \
                   f' mpi_num_procs={self.mpi_num_procs},' \
                   f' omp_num_threads={self.omp_num_threads},' \
                   f' memory={self.memory},' \
                   f' nodelist={self.nodelist})'
        return repr_str

    @property
    def work_dir(self) -> str:
        """Work directory."""
        return self._work_dir

    @work_dir.setter
    def work_dir(self, work_dir: Union[str]) -> None:
        self._work_dir = work_dir

    @property
    def scratch_dir(self) -> str:
        """Scratch directory."""
        return self._scratch_dir

    @scratch_dir.setter
    def scratch_dir(self, scratch_dir: Union[str]) -> None:
        self._scratch_dir = scratch_dir

    @property
    def mpi_num_procs(self) -> int:
        """Number of MPI processes."""
        return self._mpi_num_procs

    @mpi_num_procs.setter
    def mpi_num_procs(self, mpi_num_procs: int) -> None:
        self._mpi_num_procs = int(mpi_num_procs)

    @property
    def omp_num_threads(self) -> int:
        """Number of OpenMP threads (per MPI process)."""
        return self._omp_num_threads

    @omp_num_threads.setter
    def omp_num_threads(self, omp_num_threads: int) -> None:
        self._omp_num_threads = int(omp_num_threads)

    @property
    def memory(self) -> int:
        """Total amount of memory in MB per node."""
        return self._memory

    @memory.setter
    def memory(self, memory: int) -> None:
        self._memory = int(memory)

    @property
    def nodelist(self) -> List[str]:
        """List of nodes."""
        return self._nodelist

    @nodelist.setter
    def nodelist(self, nodelist: List[str]) -> None:
        self._nodelist = list(set(nodelist))


class Program(ABC):
    """Abstract executable program interface."""

    @staticmethod
    @abstractmethod
    def compute(molecule: Molecule,
                basis: Basis,
                qc_method: QCMethod,
                properties: Property,
                compute_config: ComputeSettings = None,
                filename: str = None,
                force_recompute: bool = False) -> OutputParser:
        """Compute method.

        The implementation of this method writes input files, executes a
        calculation, and returns an instance of OutputParser type.
        """
        pass


def validate_compute_args(molecule, basis, qc_method, properties, compute_settings, filename, force_recompute):
    """Check that arguments to __init__ are correct type."""
    if not isinstance(molecule, Molecule):
        raise TypeError('Argument molecule must be an instance of the Molecule class.')
    if not isinstance(basis, Basis):
        raise TypeError('Argument basis must be an instance of the Basis class.')
    if not isinstance(qc_method, QCMethod):
        raise TypeError('Argument qc_method must be a instance of the QCMethod class.')
    if not isinstance(properties, Property):
        raise TypeError('Argument properties must be an instance of the Property class.')
    if compute_settings and not isinstance(compute_settings, ComputeSettings):
        raise TypeError('Argument compute_settings must be an instance of ComputeSettings.')
    if filename and not isinstance(filename, str):
        raise TypeError('Argument filename must be of type str.')
    if force_recompute and not isinstance(force_recompute, bool):
        raise TypeError('Argument force_recompute must be of type bool.')
