from typing import List


class QCMethod:
    """Specify the QC method including all associated settings."""

    def __init__(self, qc_method, xc_functional=None, exchange=None, coulomb=None):
        self.settings = {}
        self.qc_method(qc_method=qc_method)
        if xc_functional is not None and qc_method != "DFT":
            raise TypeError("Specifying XC functional is only valid together with DFT.")
        if xc_functional is not None and qc_method == "DFT":
            self.xc_functional(xc_functional)
        if coulomb is not None:
            self.coulomb(coulomb)
        if exchange is not None:
            self.exchange(exchange)

    def qc_method(self, qc_method):
        if not isinstance(qc_method, str):
            raise TypeError("QC method must be given as a string.")
        self.settings.update({"qc_method": qc_method.upper()})

    def xc_functional(self, xc_functional):
        if not isinstance(xc_functional, str):
            raise TypeError("XC functional must be given as a string.")
        self.settings.update({"xc_functional": xc_functional.upper()})

    def scf_threshold(self, threshold):
        if not isinstance(threshold, float):
            raise TypeError("SCF threshold must be given as a float.")
        self.settings.update({"scf_threshold": threshold})

    def coulomb(self, coulomb):
        self.settings.update({"coulomb": coulomb})

    def exchange(self, exchange):
        self.settings.update({"exchange": exchange})

    def complate_active_space(self, number_inactive_orbitals: List[int], number_cas_orbitals: List[int], number_active_electrons: int) -> None:
        """Complete active space

        Args:
          number_inactive_orbitals: List of number of inactive (double occipied) orbitals.
          number_cas_orbitals: List of number of orbitals in the complete active space.
          number_active_electrons: Number of active electrons.
                                   // Maybe this should be infered just from the number_inactive_orbitals?
        """
        if not isinstance(number_active_electrons, int):
            raise TypeError("number_active_electrons must be given as an integer.")
        if isinstance(number_inactive_orbitals, int):
            # In case of NoSymmetry the function can take in the number of inactive orbitals as an integer.
            number_inactive_orbitals = [number_inactive_orbitals]
        if isinstance(number_cas_orbitals, int):
            # In case of NoSymmetry the function can take in the number of cas orbitals as an integer.
            number_cas_orbitals = [number_cas_orbitals]
        for number_orbitals in number_inactive_orbitals:
            if not isinstance(number_orbitals, int):
                raise TypeError("number_inactive_orbitals must only be integers.")
        for number_orbitals in number_cas_orbitals:
            if not isinstance(number_orbitals, int):
                raise TypeError("number_cas_orbitals must only be integers.")
        if len(number_inactive_orbitals) != len(number_cas_orbitals):
            raise ValueError("Dimension of number_inactive_orbitals and number_cas_orbitals must be the same.")
        self.settings.update({"number_inactive_orbitals": number_inactive_orbitals})
        self.settings.update({"number_cas_orbitals": number_cas_orbitals})
        self.settings.update({"number_active_electrons": number_active_electrons})

    def range_separation_parameter(self, mu: float) -> None:
        """Method for setting the value of the range separation parameter.
        The range separation parameter is used in srDFT.

        Args:
          mu: Range separation parameter in the unit of a.u.^-1.
        """
        if not isinstance(mu, float):
            raise TypeError("mu (the range separation parameter) must be given as a float.")
        self.settings.update({"range_separation_parameter": mu})
