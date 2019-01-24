from .dalton_ifc import DaltonIfc

programs = {
    'dalton': DaltonIfc,
}


def set_code(prg):
    try:
        return programs[prg]()
    except KeyError:
        print(f"Program {prg} not defined")
