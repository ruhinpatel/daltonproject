import warnings

import numpy as np

ELEMENTS = (
    "X",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
)


class Molecule:
    """Molecule"""
    def __init__(self, atoms: str = None, charge: int = 0, xyz: str = None) -> None:
        """Initialize Molecule class.

        Args:
          atoms: Atoms specified with elements and coordinates (and optionally labels).
          charge: Total charge of molecule.
          xyz: Path to xyz file containing atoms and coordinates (and optionally labels in a 5th column).
        """
        if not isinstance(charge, int):
            raise TypeError("Charge must be an integer.")
        self.charge = charge
        self.elements = None
        self.labels = None
        self._coordinates = None
        if atoms is not None and xyz is not None:
            raise SyntaxError("Specify either atoms or xyz.")
        if xyz is not None:
            self.xyz_reader(xyz)
        if atoms is not None:
            self.atoms(atoms)

    def atoms(self, atoms: str) -> None:
        """Specify atoms.

        Args:
          atoms: Atoms specified with elements and coordinates (and optionally labels).
        """
        if not isinstance(atoms, str):
            raise TypeError("Atoms are given as a string using either '\\n' or ';' to separate atoms.")
        if ";" in atoms:
            lines = atoms.split(";")
        elif "\n" in atoms:
            lines = atoms.split("\n")
        elif not 4 <= len(atoms.split()) <= 5:
            raise ValueError(f"Incompatible input: {atoms}")
        else:
            # Assume it is a single atom.
            lines = [atoms]

        elements = []
        labels = []
        coordinates = []
        for line in lines:
            atom = line.split()
            element = atom[0].strip().title()
            if element not in ELEMENTS:
                raise ValueError(f"Unknown element: {element}.")
            elements.append(element)
            coordinates.append(np.array([float(value) for value in atom[1:4]]))
            if len(atom) == 5:
                labels.append(atom[4].strip())
            else:
                labels.append(atom[0].strip())
        self.elements = elements
        self.labels = labels
        self.coordinates = np.array(coordinates)

    def xyz_reader(self, filename: str) -> None:
        """Read xyz file.

        Args:
          filename: Name of xyz file containing atoms and coordinates.
        """
        with open(f"{filename}", "r") as xyz_file:
            lines = xyz_file.read().split("\n")
        try:
            number_atoms = int(lines[0])
        except ValueError:
            raise TypeError("First line in xyz file cannot be converted to an integer.")
        # Remove trailing empty lines.
        while lines[-1].strip() == "":
            del lines[-1]
        if len(lines[2:]) > number_atoms:
            warnings.warn(
                f"Only {number_atoms} atoms were declared but xyz file apparently contains {len(lines[2:])} lines. Only {number_atoms} will be read."
            )
        if len(lines[2:]) < number_atoms:
            raise ValueError(f"{number_atoms} atoms were declared, but file only contains {len(lines[2:])} lines.")
        atom_lines = ""
        # Skip the declaration and comment line.
        for line in lines[2:number_atoms + 2]:
            coordinate_line = line.split()
            # We allow lines to be longer than 4 and 5 values in case the user adds comments etc.
            if len(coordinate_line) < 4:
                raise ValueError(f"Wrong number of values in line:\n{line}")
            if coordinate_line[0].strip().title() not in ELEMENTS:
                raise ValueError(f"Unknown element in line:\n{line}.")
            try:
                [float(value) for value in coordinate_line[1:4]]
            except ValueError:
                raise TypeError(f"Cannot read coordinates from line:\n{line}")
            # Add five values in case there are atom labels but remove the rest (if present).
            atom_lines += " ".join(coordinate_line[0:5]) + "\n"
        # The -1 is to remove the trailing "\n".
        self.atoms(atom_lines[:-1])

    @property
    def coordinates(self):
        return self._coordinates

    @coordinates.setter
    def coordinates(self, coordinates):
        if not len(coordinates) == self.num_atoms:
            raise Exception("Number of coordinates does not correspond to number of atoms in molecule.")
        if isinstance(coordinates, np.ndarray):
            self._coordinates = coordinates
        elif isinstance(coordinates, list):
            self._coordinates = np.array(coordinates)

    @property
    def num_atoms(self):
        return len(self.elements)
