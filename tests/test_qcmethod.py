import pytest
import daltonproject as dp


def test_qcmethod_hf():
    hf = dp.QCMethod("hf")
    assert isinstance(hf.qc_method_settings, dict)
    assert hf.qc_method_settings['qc_method'] == 'HF'


def test_qcmethod_dft():
    b3lyp = dp.QCMethod("b3lyp")
    assert isinstance(b3lyp.qc_method_settings, dict)
    assert b3lyp.qc_method_settings['qc_method'] == 'B3LYP'


def test_qcmethod_exception():
    with pytest.raises(TypeError):
        dp.QCMethod(["HF"])
