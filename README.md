# Dalton Project

The Dalton Project is a Python platform for molecular- and electronic-structure
simulations of complex systems. Documentation can be found at
[http://daltonproject.rtfd.io/](https://daltonproject.rtfd.io/)


## Installation

Download

    $ git clone https://gitlab.com/daltonproject/daltonproject.git

Change directory

    $ cd daltonproject

Install Dalton Project

    $ python setup.py install [--user]

Run tests (integration tests require that libraries are in the PATH
environment variable)

    $ pytest


## Usage

    >>> import daltonproject as dp
    >>> dalton = dp.QCProgram(program='Dalton')
    >>> dft = dp.QCMethod('DFT', 'B3LYP')
    >>> basis = dp.Basis(basis='pcseg-0')
    >>> ethanol = dp.Molecule(xyz='examples/data/ethanol.xyz', charge=0)
    >>> property = dp.Property(two_photon_absorption=True)
    >>> result = dalton.compute(dft, basis, ethanol, property)
    >>> output = dp.PostProcess(dalton, result)
    >>> for energy, cross_section in zip(output.excitation_energies, output.two_photon_cross_sections):
    ...     print(f"{energy:6.3f} {cross_section:6.3f}")
     7.177  0.143
     8.497  0.965
     8.926  0.293
     9.449  1.300
     9.620  0.727


## For developers

The code linting and formatting tools can be setup to work automatically via
pre-commit hooks. To setup the pre-commit hooks run the following from the
root of the Dalton Project directory:

    $ pip install [--user] pre-commit
    $ pre-commit install

During a **git commit**, if any pre-commit hook fails, mostly you will simply
need to **git add** the affected files and **git commit** again, because most
tools will automatically reformat the files.
