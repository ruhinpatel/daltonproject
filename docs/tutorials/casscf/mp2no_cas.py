import daltonproject as dp

molecule, basis = dp.mol_reader('pyridine.mol')
molecule.analyse_symmetry()
mp2_output = dp.dalton.DaltonPostProcess('a2c67ee100bfc492491618113ecb3b303a4cf623')

casscf = dp.QCMethod('CASSCF')
prop = dp.Property(energy=True)
nat_occs = mp2_output.natural_occupations
electrons, cas, inactive = dp.natural_occupation_analyser.pick_cas_by_thresholds(nat_occs, 1.94, 0.06)
casscf.complete_active_space(electrons, cas, inactive)
casscf.input_orbital_coefficients(mp2_output.orbital_coefficients)
casscf_result = dp.dalton.compute(molecule, basis, casscf, prop)
print('CASSCF energy =', casscf_result.energy)
# CASSCF energy = -243.699847108852

if True:  # To keep test imports from going to the top of the file.
    import numpy as np
    import os
assert electrons == 4
assert cas == [0, 2, 0, 2]
assert inactive == [11, 1, 7, 0]
assert np.allclose(casscf_result.energy, -243.699847108852)
os.remove(f'{mp2_output.filename}.out')
os.remove(f'{mp2_output.filename}.mol')
os.remove(f'{mp2_output.filename}.dal')
os.remove(f'{mp2_output.filename}.tar.gz')
os.remove(f'{casscf_result.filename}.out')
os.remove(f'{casscf_result.filename}.mol')
os.remove(f'{casscf_result.filename}.dal')
os.remove(f'{casscf_result.filename}.tar.gz')
