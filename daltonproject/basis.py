class Basis:
    """Specify the AO basis"""
    def __init__(self, basis):
        # The AO basis set
        self.basis = basis
        # The name to be used for filenames etc
        self.name = str(basis).replace("*", "s")

