[![Documentation Status](https://readthedocs.org/projects/daltonproject/badge/?version=latest)](http://daltonproject.readthedocs.io/en/latest/?badge=latest)

# Dalton Project

The Dalton Project is a platform for quantum chemistry programs and libraries that are developed by the Dalton community.
Documentation can be found on [http://daltonproject.readthedocs.io/en/latest/](http://daltonproject.readthedocs.io/en/latest/)

## For developers

The code linting tools can be setup to work automatically as pre-commits by running the following from the root of the Dalton Project directory:

    $ pip install pre-commit
    $ pre-commit install

This will ensure that the linting and style of the project is ensured with every commit.

## Installation

Download

    $ git clone https://gitlab.com/DaltonProject/daltonproject.git

Create and activate a virtual environment (python version >= 3.6)

    $ virtualenv venv -p python3.6
    $ source venv/bin/activate
    $ pip install -r requirements.txt

For the above, you may need to first install virtualenv (requires Python 3)

    $ pip install virtualenv

Add to your PATH and run tests

    $ python -m pytest
    ============================= test session starts ==============================
    platform linux -- Python 3.7.5, pytest-5.3.1, py-1.8.0, pluggy-0.13.1
    rootdir: /home/user/Programs/daltonproject
    collected 47 items

    tests/test_basis.py ....                                                 [  8%]
    tests/test_dalton_ifc.py ...                                             [ 14%]
    tests/test_integration.py ..                                             [ 19%]
    tests/test_lsdalton_ifc.py ...                                           [ 25%]
    tests/test_mol_reader.py ..                                              [ 29%]
    tests/test_molecule.py ............                                      [ 55%]
    tests/test_property.py ........                                          [ 72%]
    tests/test_qcmethod.py .......                                           [ 87%]
    tests/test_qcprogram.py ...                                              [ 93%]
    tests/test_spectrum.py ...                                               [100%]

    ============================= 47 passed in 15.42s ==============================


## Example

    >>> import daltonproject as dp
    >>> dalton = dp.QCProgram(program='Dalton')
    >>> dft = dp.QCMethod('DFT', 'B3LYP')
    >>> basis = dp.Basis(basis='pcseg-0')
    >>> ethanol = dp.Molecule(xyz='examples/data/ethanol.xyz', charge=0)
    >>> property = dp.Property(two_photon_absorption=True)
    >>> result = dalton.compute(dft, basis, ethanol, property)
    >>> output = dp.PostProcess(dalton, result)
    >>> print(output.excitation_energies)
    [7.17735687 8.49735673 8.926083   9.44892802 9.61970668]
    >>> print(output.two_photon_cross_sections)
    [0.143 0.965 0.293 1.3   0.727]
