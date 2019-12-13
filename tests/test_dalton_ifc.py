import os
import textwrap

import pytest

import daltonproject as dp


def test_get_atom_basis():
    atom_basis = dp.dalton_ifc.get_atom_basis(basis='STO-3G', num_atoms=3, labels=['O1', 'H1', 'H2'])
    assert atom_basis == ['STO-3G', 'STO-3G', 'STO-3G']
    atom_basis = dp.dalton_ifc.get_atom_basis(
        basis={'H1': 'STO-3G', 'H2': 'STO-3G', 'O1': '6-31G*'},
        num_atoms=3,
        labels=['O1', 'H1', 'H2'],
    )
    assert atom_basis == ['6-31G*', 'STO-3G', 'STO-3G']


def test_get_atom_basis_exceptions():
    with pytest.raises(KeyError):
        dp.dalton_ifc.get_atom_basis(basis={'H1': 'STO-3G', 'H2': 'STO-3G'}, num_atoms=3, labels=['O1', 'H1', 'H2'])


def test_no_rerun():
    """Testing that a calculation will not rerun if the output file exist.
    """
    file = open('5c05dc2788cae9141e36d2e25267ccb8c28ae5bc.out', 'w')
    file.write('\n@    Final HF energy:              -2.855160477243\n')
    file.close()
    file = open('5c05dc2788cae9141e36d2e25267ccb8c28ae5bc.tar.gz', 'w')
    file.write('\n\n')
    file.close()
    with pytest.warns(UserWarning):
        dalton = dp.QCProgram(program='Dalton')
        molecule = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/He.xyz'), charge=0)
        result = dalton.compute(dp.QCMethod('HF'), dp.Basis(basis='3-21G'), molecule, dp.Property(energy=True))
    output = dp.PostProcess(dalton, result)
    assert abs(output.energy - (-2.855160477243)) < 10**-11
    os.remove('5c05dc2788cae9141e36d2e25267ccb8c28ae5bc.out')
    os.remove('5c05dc2788cae9141e36d2e25267ccb8c28ae5bc.tar.gz')


@pytest.mark.parametrize(
    'method, properties, expected',
    [
        (
            ('HF', ),
            {'energy': True},
            textwrap.dedent("""\
                **DALTON INPUT
                .DIRECT
                .RUN WAVE FUNCTION
                **WAVE FUNCTIONS
                .HF
                **END OF DALTON INPUT
                """),
        ),
        (
            ('DFT', 'B3LYP'),
            {'energy': True},
            textwrap.dedent("""\
                **DALTON INPUT
                .DIRECT
                .RUN WAVE FUNCTION
                **WAVE FUNCTIONS
                .DFT
                B3LYP
                **END OF DALTON INPUT
                """),
        ),
        (
            ('DFT', 'BP86'),
            {'hfc_atoms': [1, 4]},
            textwrap.dedent("""\
                **DALTON INPUT
                .DIRECT
                .RUN RESPONSE
                **INTEGRALS
                .FC
                **RESPONSE
                .TRPFLG
                *ESR
                .ATOMS
                2
                1 4
                .FCCALC
                **WAVE FUNCTIONS
                .DFT
                BP86
                **END OF DALTON INPUT
                """),
        ),
    ],
    ids=['hf-energy', 'dft-energy', 'dft-hfc'],
)
def test_dalton_input(method, properties, expected):
    generated = dp.dalton_ifc.dalton_input(dp.qcmethod.QCMethod(*method), dp.property.Property(**properties))
    assert generated == expected
