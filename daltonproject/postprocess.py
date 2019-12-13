from .qcprogram import QCProgram


class PostProcess:
    """Class for handling post-processing of results produced by the given program.
    """
    def __init__(self, program: QCProgram, output: str) -> None:
        """Initialize PostProcess class.

        Args:
          program: QCProgram object.
          output: Name of output files without extension.
        """
        self.program = program
        self.output = output

    @property
    def energy(self):
        return self.program.energy(self.output)

    @property
    def electronic_energy(self):
        return self.program.electronic_energy(self.output)

    @property
    def nuclear_repulsion_energy(self):
        return self.program.nuclear_repulsion_energy(self.output)

    @property
    def num_electrons(self):
        return self.program.num_electrons(self.output)

    @property
    def num_orbitals(self):
        return self.program.num_orbitals(self.output)

    @property
    def mo_energies(self):
        return self.program.mo_energies(self.output)

    @property
    def final_geometry(self):
        return self.program.final_geometry(self.output)

    @property
    def excitation_energies(self):
        return self.program.excitation_energies(self.output)

    @property
    def oscillator_strengths(self):
        return self.program.oscillator_strengths(self.output)

    @property
    def two_photon_strengths(self):
        return self.program.two_photon_strengths(self.output)

    @property
    def two_photon_cross_sections(self):
        return self.program.two_photon_cross_sections(self.output)

    @property
    def hyperfine_coupling(self):
        return self.program.hyperfine_coupling(self.output)
