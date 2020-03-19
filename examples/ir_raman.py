import matplotlib.pyplot as plt

import daltonproject as dp

hf = dp.QCMethod('HF')
basis = dp.Basis(basis='pcseg-0', ri='def2-universal-JKFIT', admm='admm-1')
geo_opt = dp.Property(geometry_optimization=True)
props = dp.Property(hessian=True, dipole_gradient=True, polarizability_gradient=True)
props.polarizability_gradients(frequencies=[0.07198])
h2o2 = dp.Molecule(xyz='data/H2O2.xyz')

# First we optimize the geometry
opt_output = dp.lsdalton.compute(h2o2, basis, hf, geo_opt)
h2o2.coordinates = opt_output.final_geometry

# Then we compute the Hessian as well as dipole and polarizability gradients
prop_output = dp.lsdalton.compute(h2o2, basis, hf, props)

# Perform a vibrational analysis
vib_ana = dp.vibrational_analysis(molecule=h2o2,
                                  hessian=prop_output.hessian,
                                  dipole_gradient=prop_output.dipole_gradient,
                                  polarizability_gradient=prop_output.polarizability_gradients[0])

# Finally, we plot the IR and Raman spectra
ir_axes = dp.spectrum.plot_ir_absorption(vib_ana)
plt.show()
raman_axes = dp.spectrum.plot_raman_scattering(vib_ana)
plt.show()
