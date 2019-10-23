import daltonproject as dp
import os

# Set path to lsdalton and define LSDalton as main code
os.environ["PATH"] += os.pathsep + "/Users/simensr/Dalton/2019/frame-openrsp" 
os.environ["PATH"] += os.pathsep + "/Users/simensr/Dalton/dalton_release_2018/build/"
lsdalton = dp.set_code("lsdalton")
dalton = dp.set_code("dalton")

lsdalton.run_scf("b3lyp/6-31g","water.xyz")
energy = lsdalton.get_energy()
print("B3LYP/6-31g energy:", energy)

lsdalton.run_scf("camb3lyp/6-31g","water.xyz")
energy2 = lsdalton.get_energy()
print("CAMB3LYP/6-31g energy:", energy2)

lsdalton.run_scf("camb3lyp/6-31g**","water.xyz")
energy2 = lsdalton.get_energy()
print("CAMB3LYP/6-31g** energy:", energy2)

#lsdalton.run_scf("camb3lyp/pcseg-2","water.xyz")
#energy2 = lsdalton.get_energy()
#print("CAMB3LYP/pcseg-2 energy:", energy2)


dalton.run_scf("b3lyp/6-31g","water.xyz")
energy = dalton.get_energy()
print("Dalton B3LYP/6-31g energy:", energy)

dalton.run_scf("camb3lyp/6-31g","water.xyz")
energy2 = dalton.get_energy()
print("Dalton CAMB3LYP/6-31g energy:", energy2)

dalton.run_scf("camb3lyp/6-31g**","water.xyz")
energy2 = dalton.get_energy()
print("Dalton CAMB3LYP/6-31g** energy:", energy2)

#dalton.run_scf("camb3lyp/pcseg-2","water.xyz")
#energy2 = dalton.get_energy()
#print("Dalton CAMB3LYP/pcseg-2 energy:", energy2)
