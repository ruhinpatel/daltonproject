from .dalton_ifc import DaltonIFC
from .lsdalton_ifc import LSDaltonIFC
from .qcmethod import QCMethod
from .property import Property
from .basis import Basis
from .molecule import Molecule

__all__ = ['QCMethod', 'Property', 'Basis', 'Molecule']

programs = {'dalton': DaltonIFC, 'lsdalton': LSDaltonIFC}


def qm_program(program):
    try:
        return programs[program]()
    except KeyError:
        print(f"Program {program} not defined")

