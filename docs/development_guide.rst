Development guide
=================

Here a brief outline for the development goal, in terms of code a readability and maintainability is given.

Code Style
----------

The code style of commits to the master branch in enforced using

- `Black <https://github.com/psf/black>`_
- `flake8 <https://github.com/PyCQA/flake8>`_
- `isort <https://github.com/timothycrosley/isort>`_

These styling libraries are simply to help the code-base look uniform.
This is expected to make the code more readable for new users in the long-run.
Note that no limit is set for line-lenghts, which is normally 79 charachters for flake8.
An automatic check for these libraries can be enfored on each local commit by running the following two commands in the root of the DaltonProject directory::

    pip install pre-commit
    pre-commit install


Continuous Integration and Code Coverage
----------------------------------------

The DaltonProject uses continous integration, and code coverage.

Documentation
-------------

The documentation is compiled using `sphinx <https://github.com/sphinx-doc/sphinx>`_, and requires the theme package `sphinx rtd theme <https://github.com/readthedocs/sphinx_rtd_theme>`_.
Note that autodoc is enabled for `Google-Style DocStrings <https://google.github.io/styleguide/pyguide.html>`_.

The documentation can build from the root directory of the DaltonProject by running::

    sphinx-build documentation docs
