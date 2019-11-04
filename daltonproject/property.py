class Property:
    """Define settings to be computed"""
    def __init__(self, energy=False, gradient=False, hessian=False, geometry_optimization=False,
                 excitation_energy=False):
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

    def energy(self):
        self.settings.update({'energy': True})

    def gradient(self, method='analytic'):
        if not isinstance(method, str):
            raise TypeError("Gradient type must be given as a string")
        self.settings.update({'gradient': method.lower()})

    def hessian(self, method='analytic'):
        if not isinstance(method, str):
            raise TypeError("Hessian type must be given as a string")
        self.settings.update({'hessian': method.lower()})

    def geometry_optimization(self, method='BFGS'):
        if not isinstance(method, str):
            raise TypeError("Optimization method must be given as a string")
        self.settings.update({'geometry_optimization': method.upper()})

    def excitation_energy(self, states=5, triplet=False):
        """Compute excitation energies"""
        if not isinstance(states, int):
            raise TypeError("Number of states must be given as an integer")
        self.settings.update({'excitation_energy': states})
        if triplet:
            if not isinstance(triplet, bool):
                raise TypeError("Triplet can be either True or False")
            self.settings.update({'excitation_energy_triplet': triplet})

