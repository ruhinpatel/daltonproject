from .dalton_ifc import DaltonIfc
from .lsdalton_ifc import LSDaltonIfc
from .model import model
from .basis import basis

programs = {
    'dalton': DaltonIfc,
    'lsdalton': LSDaltonIfc,
}


def set_code(prg):
    try:
        return programs[prg]()
    except KeyError:
        print(f"Program {prg} not defined")
