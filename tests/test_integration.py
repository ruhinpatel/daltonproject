import daltonproject as dp
import numpy as np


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
