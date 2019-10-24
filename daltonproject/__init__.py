from .dalton_ifc import DaltonIFC
from .lsdalton_ifc import LSDaltonIFC
from .model import Model
from .basis import Basis

programs = {
    'dalton': DaltonIFC,
    'lsdalton': LSDaltonIFC,
}


def set_program(prg):
    try:
        return programs[prg]()
    except KeyError:
        print(f"Program {prg} not defined")
