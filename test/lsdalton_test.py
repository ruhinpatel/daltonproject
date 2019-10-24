import os
import sys

sys.path.append('..')
import daltonproject as dp

# Set path to lsdalton and define LSDalton as main code
os.environ["PATH"] += os.pathsep + "/Users/simensr/Dalton/2019/frame-openrsp"
os.environ["PATH"] += os.pathsep + "/Users/simensr/Dalton/dalton_release_2018/build/"

lsdalton = dp.set_program("lsdalton")
dalton = dp.set_program("dalton")

b3lyp = dp.Model("b3lyp")
camb3lyp = dp.Model("camb3lyp")

basis1 = dp.basis("6-31g")
basis2 = dp.basis("6-31g**")

lsdalton.run_scf(b3lyp, basis1, "water.xyz")
energy = lsdalton.get_energy()
print(b3lyp.method(), "/", basis1.get_basis(), " energy:", energy)

lsdalton.run_scf(camb3lyp, basis1, "water.xyz")
energy2 = lsdalton.get_energy()
print("CAMB3LYP/6-31g energy:", energy2)

lsdalton.run_scf(camb3lyp, basis2, "water.xyz")
energy2 = lsdalton.get_energy()
print("CAMB3LYP/6-31g** energy:", energy2)

# lsdalton.run_scf("camb3lyp/pcseg-2","water.xyz")
# energy2 = lsdalton.get_energy()
# print("CAMB3LYP/pcseg-2 energy:", energy2)


dalton.run_scf(b3lyp, basis1, "water.xyz")
energy = dalton.get_energy()
print("Dalton B3LYP/6-31g energy:", energy)

dalton.run_scf(camb3lyp, basis1, "water.xyz")
energy2 = dalton.get_energy()
print("Dalton CAMB3LYP/6-31g energy:", energy2)

dalton.run_scf(camb3lyp, basis2, "water.xyz")
energy2 = dalton.get_energy()
print("Dalton CAMB3LYP/6-31g** energy:", energy2)

# dalton.run_scf("camb3lyp/pcseg-2","water.xyz")
# energy2 = dalton.get_energy()
# print("Dalton CAMB3LYP/pcseg-2 energy:", energy2)
