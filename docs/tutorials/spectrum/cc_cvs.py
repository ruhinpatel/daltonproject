import matplotlib.pyplot as plt

import daltonproject as dp

acetone = dp.Molecule(input_file='acetone.xyz', symmetry=True)
small_basis = dp.Basis('STO-3G')

cc = dp.QCMethod('CC2')
exc = dp.Property(excitation_energies=True)
exc.excitation_energies(states=[6, 0, 0, 0], cvseparation=[[1], [0], [0], [0]])
result = dp.dalton.compute(acetone, small_basis, cc, exc)
print('Excitation energies =', result.excitation_energies)
# Excitation energies = [539.11297, 546.08841, 549.17452, 534.00583, 538.09336, 537.68136,
#                        544.34635, 534.66342, 543.10081]

print('Oscillator strengths  =', result.oscillator_strengths)
# Oscillator strengths  = [0.003327, 0.028541, 0.035838, 0.003796, 0.009135,
#                           0.018766, 0.007613, 0.000000e+00, 0.000000e+00]

ax = dp.spectrum.plot_one_photon_spectrum(result, color='k')
plt.savefig('cc_cvs.svg')

if True:
    import numpy as np
    import os

np.testing.assert_allclose(result.excitation_energies,
                           [539.11297, 546.08841, 549.17452, 552.50385, 553.09101, 559.02965],
                           atol=1e-5)
np.testing.assert_allclose(result.oscillator_strengths,
                           [3.327080e-03, 2.854097e-02, 3.583825e-02, 3.127000e-05, 3.351000e-05, 0.000000e+00],
                           atol=1e-6)
os.remove(f'{result.filename}.out')
os.remove(f'{result.filename}.mol')
os.remove(f'{result.filename}.dal')
os.remove(f'{result.filename}.tar.gz')
os.remove('STO-3G')
os.remove('cc_cvs.svg')
