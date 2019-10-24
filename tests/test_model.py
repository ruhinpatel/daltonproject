import os
import shutil
import pytest
import daltonproject as dp


def test_model_hf(tmp_path):
    os.chdir(tmp_path)
    hf = dp.Model("hf")
    assert hf.method == "HF"


def test_model_dft(tmp_path):
    os.chdir(tmp_path)
    b3lyp = dp.Model("b3lyp")
    assert b3lyp.method == "B3LYP"
