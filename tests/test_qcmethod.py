import pytest
import daltonproject as dp


def test_qcmethod_hf():
    hf = dp.QCMethod("hf")
    assert isinstance(hf.settings, dict)
    assert hf.settings['qc_method'] == 'HF'


def test_qcmethod_dft():
    dft = dp.QCMethod(qc_method="DFT", xc_functional="b3lyp")
    assert isinstance(dft.settings, dict)
    assert dft.settings['qc_method'] == 'DFT'
    assert dft.settings['xc_functional'] == 'B3LYP'
    dft = dp.QCMethod(qc_method="DFT")
    dft.xc_functional("B3LYP")
    assert dft.settings['qc_method'] == 'DFT'
    assert dft.settings['xc_functional'] == 'B3LYP'


def test_qcmethod_exception():
    with pytest.raises(TypeError):
        dp.QCMethod(["HF"])
    with pytest.raises(TypeError):
        dp.QCMethod(qc_method="DFT", xc_functional=["B3LYP"])
    with pytest.raises(TypeError):
        dp.QCMethod()
