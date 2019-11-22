import pytest

import daltonproject as dp


def test_qcmethod_hf():
    test = dp.QCMethod("hf")
    assert isinstance(test.settings, dict)
    assert test.settings["qc_method"] == "HF"


def test_qcmethod_dft():
    test = dp.QCMethod(qc_method="DFT", xc_functional="b3lyp")
    assert isinstance(test.settings, dict)
    assert test.settings["qc_method"] == "DFT"
    assert test.settings["xc_functional"] == "B3LYP"
    test = dp.QCMethod(qc_method="DFT")
    test.xc_functional("B3LYP")
    assert test.settings["qc_method"] == "DFT"
    assert test.settings["xc_functional"] == "B3LYP"


def test_qcmethod_dft_dfJ_admm():
    test = dp.QCMethod(qc_method="DFT", xc_functional="b3lyp", coulomb="df-J", exchange="ADMM")
    assert isinstance(test.settings, dict)
    assert test.settings["qc_method"] == "DFT"
    assert test.settings["xc_functional"] == "B3LYP"
    assert test.settings["coulomb"] == "df-J"
    assert test.settings["exchange"] == "ADMM"
    assert test.settings["xc_functional"] == "B3LYP"


def test_qcmethod_exception():
    with pytest.raises(TypeError):
        dp.QCMethod(["HF"])
    with pytest.raises(TypeError):
        dp.QCMethod(qc_method="DFT", xc_functional=["B3LYP"])
    with pytest.raises(TypeError):
        dp.QCMethod(qc_method="HF", xc_functional="B3LYP")
    with pytest.raises(TypeError):
        dp.QCMethod()
    with pytest.raises(TypeError):
        test = dp.QCMethod("HF")
        test.scf_threshold("1e-6")
    with pytest.raises(TypeError):
        hf = dp.QCMethod(qc_method="HF")
        hf.xc_functional("B3LYP")


def test_qcmethod_scf_threshold():
    test = dp.QCMethod("HF")
    test.scf_threshold(1e-6)
    assert pytest.approx(test.settings["scf_threshold"], 1e-6)


def test_qcmethod_range_separation_parameter():
    with pytest.raises(TypeError):
        test = dp.QCMethod("HFsrDFT")
        test.range_separation_parameter("0.4")
    with pytest.raises(TypeError):
        test = dp.QCMethod("HF")
        test.range_separation_parameter(0.4)
    test = dp.QCMethod("HFsrDFT")
    test.range_separation_parameter(0.4)
    assert pytest.approx(test.settings["range_separation_parameter"], 0.4)
    test = dp.QCMethod("HFsrDFT")
    test.range_separation_parameter(1)
    assert pytest.approx(test.settings["range_separation_parameter"], 1.0)


def test_qcmethod_complete_active_space():
    with pytest.raises(ValueError):
        test = dp.QCMethod("CASSCF")
        test.complete_active_space(6, 2, 1)
    with pytest.raises(TypeError):
        test = dp.QCMethod("CASSCF")
        test.complete_active_space(2, 4, "3")
    with pytest.raises(TypeError):
        test = dp.QCMethod("CASSCF")
        test.complete_active_space(2, "4", 3)
    with pytest.raises(TypeError):
        test = dp.QCMethod("CASSCF")
        test.complete_active_space(2.1, 4, 3)
    with pytest.raises(ValueError):
        test = dp.QCMethod("CASSCF")
        test.complete_active_space(4, [4, 1, 1], [3, 1])
    with pytest.raises(TypeError):
        test = dp.QCMethod("HF")
        test.complete_active_space(2, 4, 3)
    test = dp.QCMethod("CASSCF")
    test.complete_active_space(2, 4, 3)
    assert pytest.approx(test.settings["number_inactive_orbitals"], [3])
    assert pytest.approx(test.settings["number_cas_orbitals"], [4])
    assert pytest.approx(test.settings["number_active_electrons"], 2)
