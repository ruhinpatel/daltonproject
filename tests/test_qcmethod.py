import daltonproject as dp


def test_qcmethod_hf():
    qc_method = dp.QCMethod("hf")
    assert isinstance(qc_method.qc_method, dict)
    assert "HF" in qc_method.qc_method


def test_qcmethod_dft():
    qc_method = dp.QCMethod("b3lyp")
    assert qc_method.qc_method == "B3LYP"
