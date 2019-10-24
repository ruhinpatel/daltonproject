import os
import sys

#Import the dalton project, by first appending the main DaltonProject directory to the python path
sys.path.append('..')
import daltonproject as dp

# Set path to lsdalton. 
# ToDo: should be determined at setup. For now replace path to your lsdalton build directory 
#       if you want to run and test this script
os.environ["PATH"] += os.pathsep + "/Users/simensr/Dalton/2019/frame-openrsp"

# Define LSDalton as main code
lsdalton = dp.qm_program("lsdalton")

#Loop over DFT functionals and basis sets
for model in ["b3lyp","camb3lyp"]:
    for basis in ["6-31g","6-31g**"]:
        m = dp.QCMethod(model)
        b = dp.Basis(basis)

        lsdalton.run_scf(m, b, "water.xyz")
        energy = lsdalton.get_energy()
        print(m.qc_method, "/", b.basis, " energy:", energy)
