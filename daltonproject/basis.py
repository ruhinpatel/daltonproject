class Basis:
    """Specify the AO basis"""
    def __init__(self, basis):
        # The AO basis set can either be:
        #   1. a basis set name, indicating the same basis set will be used for all atoms, or
        #   2. a dictionary indicating that the label in the dictionary will be used to choose 
        #      a basis for each unique label
        if not isinstance(basis, str) and not isinstance(basis, dict):
            raise TypeError(f'Unsupported basis set type: {type(basis)}')
        if isinstance(basis, dict):
            for key, value in basis.items():
                if not isinstance(key, str):
                    raise TypeError(f'Invalid atom label type: {type(key)}')
                if not isinstance(value, str):
                    raise TypeError(f'Unknown basis type: {type(value)}')
        self.basis = basis

