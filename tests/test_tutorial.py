import os
import runpy
from shutil import copyfile


def test_casscf_tutorial():
    copyfile(os.path.join(os.path.dirname(__file__), '../docs/tutorials/casscf/pyridine.mol'), 'pyridine.mol')
    runpy.run_path(os.path.join(os.path.dirname(__file__), '../docs/tutorials/casscf/simple_cas.py'))
    runpy.run_path(os.path.join(os.path.dirname(__file__), '../docs/tutorials/casscf/mp2.py'))
    runpy.run_path(os.path.join(os.path.dirname(__file__), '../docs/tutorials/casscf/mp2_no_inspection.py'))
    runpy.run_path(os.path.join(os.path.dirname(__file__), '../docs/tutorials/casscf/mp2no_cas.py'))
    os.remove('pyridine.mol')


def test_spectrum_tutorial():
    copyfile(os.path.join(os.path.dirname(__file__), '../docs/tutorials/spectrum/water.xyz'), 'water.xyz')
    copyfile(os.path.join(os.path.dirname(__file__), '../docs/tutorials/spectrum/acrolein.xyz'), 'acrolein.xyz')
    runpy.run_path(os.path.join(os.path.dirname(__file__), '../docs/tutorials/spectrum/simple_tddft.py'))
    runpy.run_path(os.path.join(os.path.dirname(__file__), '../docs/tutorials/spectrum/simple_tpa.py'))
    runpy.run_path(os.path.join(os.path.dirname(__file__), '../docs/tutorials/spectrum/cvs_cc.py'))
    os.remove('water.xyz')
    os.remove('acrolein.xyz')
