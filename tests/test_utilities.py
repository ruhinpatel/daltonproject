import pytest

from daltonproject import utilities


def test_run():
    command = ['python', '--version']
    stdout, stderr, return_code = utilities.run(command)
    assert 'Python 3.' in stdout
    assert stderr == ''
    assert return_code == 0


def test_run_exceptions():
    str_1 = 'command'
    with pytest.raises(TypeError, match='Expected list, str found'):
        utilities.unique_filename(str_1)
    str_1 = 'command'
    list_2 = ['argument']
    with pytest.raises(TypeError, match='List item 1: expected str instance, list found'):
        utilities.unique_filename([str_1, list_2])
    str_1 = 'command'
    str_2 = 'argument'
    int_3 = 666
    with pytest.raises(TypeError, match='List item 2: expected str instance, int found'):
        utilities.unique_filename([str_1, str_2, int_3])


def test_unique_filename():
    str_1 = 'dal string'
    str_2 = 'mol string'
    str_3 = 'pot string'
    str_4 = 'other string'
    filename = utilities.unique_filename([str_1, str_2, str_3, str_4])
    assert filename == 'fc1feaad96f2e81497a9dd79d4044531e4c9a57e'


def test_unique_filename_exceptions():
    str_1 = 'dal string'
    with pytest.raises(TypeError, match='Expected list, str found'):
        utilities.unique_filename(str_1)
    str_1 = 'dal string'
    list_2 = ['mol string']
    with pytest.raises(TypeError, match='List item 1: expected str instance, list found'):
        utilities.unique_filename([str_1, list_2])
    str_1 = 'dal string'
    str_2 = 'mol string'
    int_3 = 666
    with pytest.raises(TypeError, match='List item 2: expected str instance, int found'):
        utilities.unique_filename([str_1, str_2, int_3])
