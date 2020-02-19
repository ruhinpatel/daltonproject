from typing import Dict, Union


def validate_basis(basis: Union[Dict[str, str], str]) -> None:
    """Validate basis set.

    Args:
        basis: Basis set (str or dict)
    """
    if not isinstance(basis, str) and not isinstance(basis, dict):
        raise TypeError(f'Unsupported basis set type: {type(basis)}')
    if isinstance(basis, dict):
        for key, value in basis.items():
            if not isinstance(key, str):
                raise TypeError(f'Invalid atom label type: {type(key)}')
            if not isinstance(value, str):
                raise TypeError(f'Unknown basis type: {type(value)}')


class Basis:
    """Specify the AO basis.
    """
    def __init__(self, basis: Union[Dict[str, str], str], ri=None, admm=None) -> None:
        """Initialize Basis class.

        Args:
            basis: Basis set for molecule. Can be a string, if same basis set
                should be applied to all atoms. Can be a dict of the type
                {atom_name: basis} if different basis sets are to be used for
                different atoms.
            ri: Basis set for RI (optional). Follows same format as basis.
            admm: Basis set for ADMM (optional). Follows same format as basis.
        """
        validate_basis(basis)
        self.basis = basis
        if ri is not None:
            validate_basis(ri)
            self.ri = ri
        if admm is not None:
            validate_basis(admm)
            self.admm = admm
