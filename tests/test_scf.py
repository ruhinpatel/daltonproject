import os
import shutil
import pytest
import daltonproject as dp


@pytest.mark.skipif(shutil.which('dalton') is None, reason="dalton not inpath")
def test_hf(tmp_path):
    os.chdir(tmp_path)
    prg = dp.set_code('dalton')
    with open('h2o.xyz', 'w') as xyz:
        xyz.write("""\
3
Water
O   0.0   0.0   0.0
H   0.0   1.4   1.1
H   0.0  -1.4   1.1
""")
    prg.run_scf('HF/6-31G', 'h2o.xyz')
    assert prg.get_energy() == pytest.approx(-75.641525)


@pytest.mark.skipif(shutil.which('dalton') is None, reason="dalton not in path")
def test_dft(tmp_path):
    os.chdir(tmp_path)
    prg = dp.set_code('dalton')
    with open('h2o.xyz', 'w') as xyz:
        xyz.write("""\
3
Water
O   0.0   0.0   0.0
H   0.0   1.4   1.1
H   0.0  -1.4   1.1
""")
    prg.run_scf('B3LYP/6-31G', 'h2o.xyz')
    assert prg.get_energy() == pytest.approx(-76.084048)
