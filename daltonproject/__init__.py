from .dalton_ifc import DaltonIFC
from .lsdalton_ifc import LSDaltonIFC
from .model import Model
from .basis import Basis
from .molecule import Molecule

__all__ = ['Model', 'Basis', 'Molecule']

programs = {'dalton': DaltonIFC,
            'lsdalton': LSDaltonIFC}


def set_program(program):
    try:
        return programs[program]()
    except KeyError:
        print(f"Program {program} not defined")
