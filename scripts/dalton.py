import daltonproject as dp

dalton = dp.QCProgram(program='dalton')

hf = dp.QCMethod(qc_method='HF')
basis = dp.Basis(basis='pcseg-1')
water = dp.Molecule(xyz='water.xyz')
energy = dp.Property(energy=True)

result = dalton.compute(hf, basis, water, energy)

output = dp.PostProcess(dalton, result)
energy = output.energy
print(energy)
electronic_energy = output.electronic_energy
print(electronic_energy)
nuclear_repulsion = output.nuclear_repulsion_energy
print(nuclear_repulsion)
num_electrons = output.num_electrons
print(num_electrons)
num_orbitals = output.num_orbitals
print(num_orbitals)
mo_energies = output.mo_energies
print(mo_energies)