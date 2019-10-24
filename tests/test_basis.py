import os
import shutil
import pytest
import daltonproject as dp


def test_basis(tmp_path):
    os.chdir(tmp_path)
    basis = dp.Basis("6-31G*")
    assert basis.get_basis() == "6-31G*"


def test_name(tmp_path):
    os.chdir(tmp_path)
    basis = dp.Basis("6-31G*")
    assert basis.get_name() == "6-31Gs"
