import os
import shutil
import pytest
import daltonproject as dp


def test_model_hf(tmp_path):
    os.chdir(tmp_path)
    hf = dp.QCMethod("hf")
    assert hf.qc_method == "HF"


def test_model_dft(tmp_path):
    os.chdir(tmp_path)
    b3lyp = dp.QCMethod("b3lyp")
    assert b3lyp.qc_method == "B3LYP"
