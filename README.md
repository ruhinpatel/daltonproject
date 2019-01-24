# Dalton Project

The Dalton Project is a platform for quantum chemistry codes
...

## Example

    >>> import daltonproject as dp
    >>> prg = dp.set_code('dalton')
    >>> prg.run_scf('HF/STO-3G', 'sample_molecules/ethanol.xyz')
    >>> prg.get_energy()
    -152.129820186863



