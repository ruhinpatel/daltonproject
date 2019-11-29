Development guide
=================

Here is a brief outline for the development goal in terms of code, readability, and maintainability.

Code Style
----------

The code style of commits to the master branch is enforced using

- `Black <https://github.com/psf/black>`_
- `flake8 <https://github.com/PyCQA/flake8>`_
- `isort <https://github.com/timothycrosley/isort>`_

These styling libraries are to help the code-base look uniform. 
This is expected to make the code more readable for new users in the long-run. 
Note that no limit is set for line-lengths, which is usually 79 characters for flake8. 
An automatic check for these libraries can be enforced on each local commit by running the following two commands in the root of the DaltonProject directory::

    $ pip install pre-commit
    $ pre-commit install

During a **git commit** if either **Black** or **isort** fails, simply **git add** and **git commit** again.
Black and isort will automatically reformat the files.

If you manually want to check that the code is compliant with the GitLab-CI runner, you can run the following commands::

    $ black --line-length=5000 --check daltonproject/*.py tests/*.py scripts/*.py
    $ flake8 --max-line-length=5000 --ignore=E203,E501,W503 --select=C,E,F,W,B,B950 daltonproject/*.py tests/*.py scripts/*.py

Black will automatically reformat the code if **--check** is **removed** from the command.

Continuous Integration and Code Coverage
----------------------------------------

The DaltonProject uses continuous integration and code coverage.

Documentation
-------------

The documentation is compiled using `sphinx <https://github.com/sphinx-doc/sphinx>`_.
The documentation is automatically hosted using `Read the Docs <https://readthedocs.org/>`_.
Note that **autodoc** is enabled for `Google-Style DocStrings <https://google.github.io/styleguide/pyguide.html>`_.

The documentation can be generated locally by running the following command::

    $ sphinx-build docs local_docs

This requires `sphinx rtd theme <https://github.com/readthedocs/sphinx_rtd_theme>`_.
This theme is available through **pip** and **conda**::

    $ conda install -c anaconda sphinx_rtd_theme 
    $ pip install sphinx_rtd_theme 
