import daltonproject as dp


def test_property_init():
    properties = dp.Property()
    properties.energy()
    assert "energy" in properties.settings
    energy = dp.Property(energy=True)
    assert "energy" in energy.settings


def test_property_energy():
    properties = dp.Property()
    properties.energy()
    assert "energy" in properties.settings


def test_property_excitation_energies():
    properties = dp.Property()
    properties.excitation_energy(states=2, triplet=True)
    assert 'excitation_energy' in properties.settings
    assert properties.settings['excitation_energy'] == 2
    assert properties.settings['excitation_energy_triplet']
