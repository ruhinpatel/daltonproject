import os
import textwrap

import numpy as np
import pytest

import daltonproject as dp
import daltonproject.dalton_ifc as dalton_ifc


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
        dalton_ifc.get_atom_basis(basis={'H1': 'STO-3G', 'H2': 'STO-3G'}, num_atoms=3, labels=['O1', 'H1', 'H2'])


def test_get_orbital_coefficients():
    dalton = dp.QCProgram(program='Dalton')
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/input_He_nosym'))
    reference = np.array([[1.00000010e00, -1.93982765e00, 0.00000000e00, 0.00000000e00, 0.00000000e00],
                          [-1.15851440e-07, 2.18241415e00, 0.00000000e00, 0.00000000e00, 0.00000000e00],
                          [0.00000000e00, 0.00000000e00, 0.00000000e00, 0.00000000e00, 1.00000000e00],
                          [0.00000000e00, 0.00000000e00, 1.00000000e00, 0.00000000e00, 0.00000000e00],
                          [0.00000000e00, 0.00000000e00, 0.00000000e00, 1.00000000e00, 0.00000000e00]])
    coeff = output.orbital_coefficients
    assert np.all(abs(reference - coeff)) < 1e-7
    dalton = dp.QCProgram(program='Dalton')
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/big_mo_coeffs'))
    reference = np.array([[1.34660177e-02, 1.34660177e+01, 1.34660177e+02, 1.34660177e+03, 1.34660177e+04],
                          [6.79861109e-02, 6.79861109e+01, 6.79861109e+02, 6.79861109e+03, 6.79861109e+04],
                          [1.11279269e-01, 1.11279269e+02, 1.11279269e+03, 1.11279269e+04, 1.11279269e+05],
                          [-9.36562754e-02, -9.36562754e+01, -9.36562754e+02, -9.36562754e+03, -9.36562754e+04],
                          [-9.40795795e-03, -9.40795795e+00, -9.40795795e+01, -9.40795795e+02, -9.40795795e+03]])
    coeff = output.orbital_coefficients
    assert np.allclose(reference, coeff)
    dalton = dp.QCProgram(program='Dalton')
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/input_He'))
    reference = {
        1: np.array([[1.00000010e00, -1.93982765e00], [-1.16153510e-07, 2.18241415e00]]), 2: np.array([[1.0]]), 3:
        np.array([[1.0]]), 5: np.array([[1.0]])
    }
    coeff = output.orbital_coefficients
    assert np.all(abs(reference[1] - coeff[1])) < 1e-7
    assert np.all(abs(reference[2] - coeff[2])) < 1e-7
    assert np.all(abs(reference[3] - coeff[3])) < 1e-7
    assert np.all(abs(reference[5] - coeff[5])) < 1e-7


def test_get_num_orbitals():
    dalton = dp.QCProgram(program='Dalton')
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/input_He_nosym'))
    orbitals = output.num_orbitals
    orbitals_reference = 5
    assert orbitals == orbitals_reference
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/input_He'))
    orbitals = output.num_orbitals
    orbitals_reference = [2, 1, 1, 0, 1, 0, 0, 0]
    assert orbitals == orbitals_reference


def test_get_num_basis_functions():
    dalton = dp.QCProgram(program='Dalton')
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/input_He_nosym'))
    bf = output.num_basis_functions
    bf_reference = 5
    assert bf == bf_reference
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/input_He'))
    bf = output.num_basis_functions
    bf_reference = [2, 1, 1, 0, 1, 0, 0, 0]
    assert bf == bf_reference


def test_hfsrdft_input():
    with open(os.path.join(os.path.dirname(__file__), 'data/hfsrdft.dal'), 'r') as file:
        reference = file.read()
    qcmethod = dp.QCMethod('HFSRDFT', 'SRXPBEGWS SRCPBEGWS')
    qcmethod.range_separation_parameter(0.4)
    input_file = dp.dalton_ifc.dalton_input(qcmethod, dp.Property(energy=True))
    assert input_file == reference


def test_mp2srdft_input():
    with open(os.path.join(os.path.dirname(__file__), 'data/mp2srdft.dal'), 'r') as file:
        reference = file.read()
    qcmethod = dp.QCMethod('MP2SRDFT', 'SRXPBEGWS SRCPBEGWS')
    qcmethod.range_separation_parameter(0.4)
    input_file = dp.dalton_ifc.dalton_input(qcmethod, dp.Property(energy=True))
    assert input_file == reference


def test_no_rerun():
    """Testing that a calculation will not rerun if the output file exist.
    """
    file = open('b5eada478eddacc04482ae7c4d586d7c798afbed.out', 'w')
    file.write('\n@    Final HF energy:              -2.855160477243\n')
    file.close()
    file = open('b5eada478eddacc04482ae7c4d586d7c798afbed.tar.gz', 'w')
    file.write('\n\n')
    file.close()
    with pytest.warns(UserWarning):
        dalton = dp.QCProgram(program='Dalton')
        molecule = dp.Molecule(xyz=os.path.join(os.path.dirname(__file__), 'data/He.xyz'), charge=0)
        result = dalton.compute(dp.QCMethod('HF'), dp.Basis(basis='3-21G'), molecule, dp.Property(energy=True))
    output = dp.PostProcess(dalton, result)
    assert abs(output.energy - (-2.855160477243)) < 1e-11
    os.remove('b5eada478eddacc04482ae7c4d586d7c798afbed.out')
    os.remove('b5eada478eddacc04482ae7c4d586d7c798afbed.tar.gz')


def test_get_natural_occupations():
    dalton = dp.QCProgram(program='Dalton')
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/mp2_He'))
    nat_occ = output.natural_occupations
    nat_occ_reference = {
        1: [1.99090161, 0.00484282], 2: [0.00141853], 3: [0.00141853], 4: [], 5: [0.00141853], 6: [], 7: [], 8: []
    }
    for key in nat_occ_reference:
        assert np.all(nat_occ[key] == nat_occ_reference[key])
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/mp2_He_nosym'))
    nat_occ = output.natural_occupations
    nat_occ_reference = {1: [1.99090161, 0.00484282, 0.00141853, 0.00141853, 0.00141853]}
    for key in nat_occ_reference:
        assert np.all(nat_occ[key] == nat_occ_reference[key])
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/ci_He'))
    nat_occ = output.natural_occupations
    nat_occ_reference = {
        1: [1.985492101, 0.008323780], 2: [0.002061373], 3: [0.002061373], 4: [], 5: [0.002061373], 6: [], 7: [], 8:
        []
    }
    for key in nat_occ_reference:
        assert np.all(nat_occ[key] == nat_occ_reference[key])
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/ci_He_nosym'))
    nat_occ = output.natural_occupations
    nat_occ_reference = {1: [1.985492101, 0.008323780, 0.002061373, 0.002061373, 0.002061373]}
    for key in nat_occ_reference:
        assert np.all(nat_occ[key] == nat_occ_reference[key])


def test_casscf_input():
    with open(os.path.join(os.path.dirname(__file__), 'data/casscf.dal'), 'r') as file:
        reference = file.read()
    dalton = dp.QCProgram(program='Dalton')
    # Can just use the output from an mp2srdft calculation for this test.
    mp2_output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/mp2srdft_Be'))
    electrons, cas, inactive = mp2_output.pick_cas_by_thresholds(1.97, 0.01)
    casscf = dp.QCMethod('CASSCF')
    casscf.complete_active_space(electrons, cas, inactive)
    casscf.input_orbital_coefficients(mp2_output.orbital_coefficients)
    input_file = dp.dalton_ifc.dalton_input(casscf, dp.Property(energy=True))
    assert input_file == reference


def test_casscf_exceptions():
    dalton = dp.QCProgram(program='Dalton')
    mp2_output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/mp2srdft_Be'))
    electrons, cas, inactive = mp2_output.pick_cas_by_thresholds(1.97, 0.01)
    casscf = dp.QCMethod('CASSCF')
    casscf.complete_active_space(electrons, cas, inactive)
    with pytest.raises(AttributeError):
        dp.dalton_ifc.dalton_input(casscf, dp.Property(energy=True))


def test_cassrdft_input():
    with open(os.path.join(os.path.dirname(__file__), 'data/cassrdft.dal'), 'r') as file:
        reference = file.read()
    dalton = dp.QCProgram(program='Dalton')
    # Can just use the output from an mp2srdft calculation for this test.
    mp2_output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/mp2srdft_Be'))
    electrons, cas, inactive = mp2_output.pick_cas_by_thresholds(1.97, 0.01)
    cassrdft = dp.QCMethod('CASsrDFT', 'SRXPBEGWS SRCPBEGWS')
    cassrdft.range_separation_parameter(0.4)
    cassrdft.complete_active_space(electrons, cas, inactive)
    cassrdft.input_orbital_coefficients(mp2_output.orbital_coefficients)
    input_file = dp.dalton_ifc.dalton_input(cassrdft, dp.Property(energy=True))
    assert input_file == reference


def test_cassrdft_exceptions():
    dalton = dp.QCProgram(program='Dalton')
    mp2_output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/mp2srdft_Be'))
    electrons, cas, inactive = mp2_output.pick_cas_by_thresholds(1.97, 0.01)
    cassrdft = dp.QCMethod('CASsrDFT', 'SRXPBEGWS SRCPBEGWS')
    cassrdft.range_separation_parameter(0.4)
    cassrdft.complete_active_space(electrons, cas, inactive)
    with pytest.raises(AttributeError):
        dp.dalton_ifc.dalton_input(cassrdft, dp.Property(energy=True))


def test_punch_orbitals():
    dalton = dp.QCProgram(program='Dalton')
    output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/deleteorbitals_Ne'))
    reference = (
        '  0.98193507302637 -0.11438139672414  0.08851269889772  0.00000000000000\n  0.00000000000000\n -0.06932190849722  0.52375771268112  0.49857107704165  0.00000000000000\n  0.00000000000000\n -0.00000000000000 -0.00000000000000 -0.00000000000000  1.00000000000000\n  0.00000000000000\n  0.00000000000000  0.00000000000000  0.00000000000000  0.00000000000000\n  1.00000000000000\n  0.00000000000000  0.00000000000000  0.00000000000000  0.00000000000000\n  0.00000000000000\n  0.52809446965387  0.52809446965387\n  0.00000000000000  0.00000000000000\n  0.52809446965387  0.52809446965387\n  0.00000000000000  0.00000000000000\n  1.00000000000000\n  0.52809446965387  0.52809446965387\n  0.00000000000000  0.00000000000000\n  1.00000000000000\n  1.00000000000000',
        [1, 1, 1, 0, 1, 0, 0, 0])
    assert dp.dalton_ifc.punch_orbitals(output.orbital_coefficients) == reference


def test_casscf_deleted_orbitals():
    with open(os.path.join(os.path.dirname(__file__), 'data/casscf_deletedorbitals.dal'), 'r') as file:
        reference = file.read()
    dalton = dp.QCProgram(program='Dalton')
    # Can just use the output from an mp2srdft calculation for this test.
    mp2_output = dp.PostProcess(dalton, os.path.join(os.path.dirname(__file__), 'data/deleteorbitals_Ne'))
    electrons, cas, inactive = mp2_output.pick_cas_by_thresholds(1.97, 0.01)
    casscf = dp.QCMethod('CASSCF')
    casscf.complete_active_space(electrons, cas, inactive)
    casscf.input_orbital_coefficients(mp2_output.orbital_coefficients)
    input_file = dp.dalton_ifc.dalton_input(casscf, dp.Property(energy=True))
    assert input_file == reference


def test_one_photon_excitation_input():
    with open(os.path.join(os.path.dirname(__file__), 'data/singlet_excitation.dal'), 'r') as file:
        reference = file.read()
    prop = dp.Property()
    prop.excitation_energy(states=[1, 2, 3, 4])
    input_file = dp.dalton_ifc.dalton_input(dp.QCMethod('HF'), prop)
    assert input_file == reference
    with open(os.path.join(os.path.dirname(__file__), 'data/triplet_excitation_nosym.dal'), 'r') as file:
        reference = file.read()
    prop = dp.Property()
    prop.excitation_energy(states=5, triplet=True)
    input_file = dp.dalton_ifc.dalton_input(dp.QCMethod('HF'), prop)
    assert input_file == reference


def test_two_photon_excitation_input():
    with open(os.path.join(os.path.dirname(__file__), 'data/2pa.dal'), 'r') as file:
        reference = file.read()
    prop = dp.Property()
    prop.two_photon_absorption(states=[1, 2, 3, 4])
    input_file = dp.dalton_ifc.dalton_input(dp.QCMethod('HF'), prop)
    assert input_file == reference
    with open(os.path.join(os.path.dirname(__file__), 'data/2pa_nosym.dal'), 'r') as file:
        reference = file.read()
    prop = dp.Property()
    prop.two_photon_absorption(states=5)
    input_file = dp.dalton_ifc.dalton_input(dp.QCMethod('HF'), prop)
    assert input_file == reference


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
                *ORBITAL INPUT
                .PUNCHOUTORBITALS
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
                *ORBITAL INPUT
                .PUNCHOUTORBITALS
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
                *ORBITAL INPUT
                .PUNCHOUTORBITALS
                **END OF DALTON INPUT
                """),
        ),
        (
            ('MP2', ),
            {'energy': True},
            textwrap.dedent("""\
                **DALTON INPUT
                .DIRECT
                .RUN WAVE FUNCTION
                **WAVE FUNCTIONS
                .HF
                .MP2
                *ORBITAL INPUT
                .PUNCHOUTORBITALS
                **END OF DALTON INPUT
                """),
        ),
    ],
    ids=['hf-energy', 'dft-energy', 'dft-hfc', 'mp2-energy'],
)
def test_dalton_input(method, properties, expected):
    generated = dp.dalton_ifc.dalton_input(dp.qcmethod.QCMethod(*method), dp.property.Property(**properties))
    assert generated == expected
