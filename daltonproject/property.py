class Property:
    """Define settings to be computed"""

    def __init__(self, energy=False, gradient=False, hessian=False, geometry_optimization=False, excitation_energy=False, two_photon_absorption=False):
        self.settings = {}
        if energy:
            self.energy()
        if gradient:
            self.gradient()
        if hessian:
            self.hessian()
        if geometry_optimization:
            self.geometry_optimization()
        if excitation_energy:
            self.excitation_energy()
        if two_photon_absorption:
            self.two_photon_absorption()

    def energy(self):
        self.settings.update({"energy": True})

    def gradient(self, method="analytic"):
        if not isinstance(method, str):
            raise TypeError("Gradient type must be given as a string")
        self.settings.update({"gradient": method.lower()})

    def hessian(self, method="analytic"):
        if not isinstance(method, str):
            raise TypeError("Hessian type must be given as a string")
        self.settings.update({"hessian": method.lower()})

    def geometry_optimization(self, method="BFGS"):
        if not isinstance(method, str):
            raise TypeError("Optimization method must be given as a string")
        self.settings.update({"geometry_optimization": method.upper()})

    def excitation_energy(self, states=5, triplet=False):
        """Compute excitation energies"""
        if not isinstance(states, int):
            raise TypeError("Number of states must be given as an integer")
        if not isinstance(triplet, bool):
            raise TypeError("Triplet can be either True or False")

        self.settings.update({"excitation_energy": states})
        if triplet:
            self.settings.update({"excitation_energy_triplet": triplet})

    def two_photon_absorption(self, states=5):
        """Compute two-photon absorption strengths"""
        if isinstance(states, int):
            self.settings.update({"two_photon_absorption": states})
        else:
            raise TypeError("Number of states must be given as an integer")
