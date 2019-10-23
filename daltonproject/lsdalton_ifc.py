import pathlib
import re
import subprocess
from .platform import Platform
from . import xyz2molecule


class LSDaltonIfc(Platform):

    def setup_input(self, method, xyz):
        dal, basis = method.split('/')
        self.dal   = dal.lower()
        self.mol   = pathlib.Path(xyz).stem
        self.basis = basis
        self.out   = f'{self.dal}_{self.mol}'
        self.setup_dal()
        self.setup_mol(xyz)

    def setup_dal(self):
        with open(f'{self.dal}.dal', 'w') as dal:
            if self.dal.lower() == "hf":
                wf = "HF"
            else:
                wf = f"DFT\n{self.dal.upper()}"
            dal.write(f"""\
**GENERAL
.NOGCBASIS
**WAVE FUNCTION
.{wf}
*END OF INPUT
""")

    def setup_mol(self, xyz):
        with open(xyz) as f:
            with open(f'{self.mol}.mol', 'w') as g:
                xyz2molecule.main(f, g, basis=self.basis)

    def run_scf(self, method, xyz):
        self.setup_input(method, xyz)
        subprocess.run(
            ['lsdalton', self.dal, self.mol],
            stdout=open(f'{self.out}.log', 'w'),
            stderr=subprocess.STDOUT,
        )

    def get_energy(self):
        lines = open(f'{self.out}.out').read()
        match = re.search(r'\n *Final.*energy: +(.*)\n', lines)
        energy = float(match.group(1))
        return energy
