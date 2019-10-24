import os
import sys

sys.path.append('..')
import daltonproject as dp

# Set path to lsdalton and define LSDalton as main code
os.environ["PATH"] += os.pathsep + "/Users/simensr/Dalton/2019/frame-openrsp"
os.environ["PATH"] += os.pathsep + "/Users/simensr/Dalton/dalton_release_2018/build/"

lsdalton = dp.set_program("lsdalton")
dalton = dp.set_program("dalton")

for model in ["b3lyp","camb3lyp"]:
    for basis in ["6-31g","6-31g**"]:
        m = dp.Model(model)
        b = dp.Basis(basis)

        lsdalton.run_scf(m, b, "water.xyz")
        energy = lsdalton.get_energy()
        print(m.method, "/", b.basis, " energy:", energy)
