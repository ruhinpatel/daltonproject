import numpy as np

import daltonproject as dp


def test_tpa():
    dalton = dp.QCProgram(program="Dalton")
    hf = dp.QCMethod("HF")
    basis = dp.Basis(basis="pcseg-0")
    energy = dp.Property(energy=True, two_photon_absorption=True)
    water = dp.Molecule(xyz="sample_molecules/water.xyz", charge=0)
    result = dalton.compute(hf, basis, water, energy)
    output = dp.PostProcess(dalton, result)
    assert np.allclose(-75.702096519278, output.energy)
    assert np.allclose([9.21080934, 12.0584537, 12.58553825, 13.41155621, 16.55956801], output.excitation_energies)
    assert np.allclose([1.18, 2.48, 6.39, 14.2, 14.9], output.two_photon_strengths)
    assert np.allclose([0.0732, 0.264, 0.741, 1.87, 2.99], output.two_photon_cross_sections)

    excita = dp.Property(excitation_energy=True)
    result = dalton.compute(hf, basis, water, excita)
    output_excita = dp.PostProcess(dalton, result)
    assert np.allclose(output.excitation_energies, output_excita.excitation_energies)


def test_lsdalton_geo_dfJ_admm():
    lsdalton = dp.QCProgram(program="LSDalton")
    b3lyp = dp.QCMethod("DFT", "B3LYP")
    basis = dp.Basis(basis="pcseg-0", ri="df-def2", admm="admm-1")
    geo = dp.Property(geometry_optimization=True)
    water = dp.Molecule(xyz="sample_molecules/water.xyz", charge=0)
    result = lsdalton.compute(b3lyp, basis, water, geo)
    output = dp.PostProcess(lsdalton, result)
    assert np.allclose(-76.143249869196, output.energy)
    assert np.allclose([[1.00965305e-01, 0.00000000e00, 0.00000000e00], [7.08119347e-01, 0.00000000e00, 7.95315699e-01], [7.08119347e-01, 0.00000000e00, -7.95315699e-01]], output.final_geometry)
