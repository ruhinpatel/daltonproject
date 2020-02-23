"""QCProgram abstract class.

Defines methods that are required for interfaces to external programs that will
run executables."""
from abc import ABC, abstractmethod

from .basis import Basis
from .molecule import Molecule
from .postprocess import PostProcess
from .property import Property
from .qcmethod import QCMethod


class QCProgram(ABC):
    """Quantum chemistry program interfaces."""

    @staticmethod
    @abstractmethod
    def compute(molecule: Molecule,
                basis: Basis,
                qc_method: QCMethod,
                properties: Property,
                filename: str = None,
                force_rerun: bool = False) -> PostProcess:
        """The implementation of this method writes input files, executes a
        calculation, and returns an instance of PostProcess type."""
        pass
