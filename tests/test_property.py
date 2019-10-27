import daltonproject as dp


def test_property_init():
    properties = dp.Property()
    properties.energy()
    assert "energy" in properties.property_settings
    energy = dp.Property(energy=True)
    assert "energy" in energy.property_settings


def test_property_energy():
    properties = dp.Property()
    properties.energy()
    assert "energy" in properties.property_settings


def test_property_excitation_energies():
    properties = dp.Property()
    properties.excitation_energy(states=2, triplet=True)
    assert 'excitation_energy' in properties.property_settings
    assert properties.property_settings['excitation_energy'] == 2
    assert properties.property_settings['excitation_energy_triplet']
