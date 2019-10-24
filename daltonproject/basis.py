class Basis:
    """Specify the AO basis"""
    def __init__(self, basis):
        # The AO basis set can either be:
        #   1. a basis set name, indicating the same basis set will be used for all atoms, or
        #   2. a dictionary indicating that the label in the dictionary will be used to choose 
        #      a basis for each unique label
        self.basis = basis
        # The name to be used for filenames etc
        self.name = str(basis).replace("*", "s")

