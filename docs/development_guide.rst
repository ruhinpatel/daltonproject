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
    
During a **git commit** if either **Black** or **isort** fails, simply **git add** and **git commit** again.
Black and isort will automatically reformat the files.

Continuous Integration and Code Coverage
----------------------------------------

The DaltonProject uses continous integration, and code coverage.

Documentation
-------------

The documentation is compiled using `sphinx <https://github.com/sphinx-doc/sphinx>`_.
The documentation is automatically hosted using `Read the Docs <https://readthedocs.org/>`_.
Note that autodoc is enabled for `Google-Style DocStrings <https://google.github.io/styleguide/pyguide.html>`_.

