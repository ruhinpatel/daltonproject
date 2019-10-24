from unittest.mock import patch
import pytest
import daltonproject as dp


def test_define_mol_from_xyz():
    ifc = dp.LSDaltonIFC()
    ifc.basis = dp.Basis('STO-3G')
    ifc.mol = 'h2o'
    with patch('builtins.open') as mock_open:
        ifc.setup_mol('h2o.xyz')
    assert ifc.mol == 'h2o'
    mock_open.assert_called_with('h2o.mol', 'w')


def test_define_dal_for_hf():
    ifc = dp.LSDaltonIFC()
    ifc.dal = 'hf'
    with patch('builtins.open') as mock_open:
        ifc.setup_dal()
    mock_open.assert_called_with('hf.dal', 'w')
    mock_open().__enter__().write.assert_called_with('''\
**GENERAL
.NOGCBASIS
**WAVE FUNCTION
.HF
*END OF INPUT
'''
    )

def test_define_dal_for_dft():
    ifc = dp.LSDaltonIFC()
    ifc.dal = 'b3lyp'
    with patch('builtins.open') as mock_open:
        ifc.setup_dal()
    mock_open.assert_called_with('b3lyp.dal', 'w')
    mock_open().__enter__().write.assert_called_with('''\
**GENERAL
.NOGCBASIS
**WAVE FUNCTION
.DFT
B3LYP
*END OF INPUT
'''
    )


def test_get_hf_energy():
    sample = """
    ...
     Final HF energy:             -76.026984187251
    ...
    """

    ifc = dp.LSDaltonIFC()
    ifc.out = ''
    with patch('builtins.open') as mock_open:
        mock_open().read.return_value = sample
        e_scf = ifc.get_energy()
    assert e_scf == pytest.approx(-76.0269841)


def test_get_dft_energy():
    sample = """
    ...
     Final DFT energy:            -76.084048671660                 
    ...
    """

    ifc = dp.LSDaltonIFC()
    ifc.out = ''
    with patch('builtins.open') as mock_open:
        mock_open().read.return_value = sample
        e_scf = ifc.get_energy()
    assert e_scf == pytest.approx(-76.0840487)

