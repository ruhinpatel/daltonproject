class Property:
    def __init__(self, energy=False, gradient=False, hessian=True, geometry_optimization=False):
        self.properties = {}
        if energy:
            self.energy()
        if gradient:
            self.gradient()
        if hessian:
            self.hessian()
        if geometry_optimization:
            self.geometry_optimization()

    def energy(self):
        self.properties.update({'energy': True})

    def gradient(self, gradient_type='analytic'):
        self.properties.update({'gradient': gradient_type})

    def hessian(self, hessian_type='analytic'):
        self.properties.update({'hessian': hessian_type})

    def geometry_optimization(self, method='BFGS'):
        self.properties.update({'geometry_optimization': method})

    def excitation_energy(self, states=5, triplet=False):
        """Compute excitation energies"""
        self.properties.update({'excitation_energy': states})
        if triplet:
            self.properties.update({'excitation_energy_triplet': triplet})

