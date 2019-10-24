import daltonproject as dp


def test_property_init():
    energy = dp.Property(energy=True)
    assert "energy" in energy.properties
