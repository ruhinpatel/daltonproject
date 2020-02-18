# start by building the basic container
FROM archlinux/base
MAINTAINER Peter Reinholdt <peter.reinholdt@gmail.com>

WORKDIR /dalton/
RUN pacman -Syu --noconfirm python gcc gcc-fortran git cmake make lapack; git clone --recursive https://gitlab.com/dalton/dalton.git; cd dalton; python setup --extra-cxx-flags="-march=x86-64"; cd build; make; rm -fr ../DALTON;  pacman -R --noconfirm gcc gcc-fortran git texinfo guile make perl-timedate perl-mailtools perl-error python cmake icu libxml2 shared-mime-info

WORKDIR /lsdalton/
RUN pacman -Syu --noconfirm python gcc gcc-fortran git cmake make lapack python-cffi python-pip python-numpy python-scipy; git clone --recursive https://gitlab.com/dalton/lsdalton.git; cd lsdalton; python setup --extra-cxx-flags="-march=x86-64" -DENABLE_PYTHON_INTERFACE=ON ; cd build; mkdir generated; make; make install; rm -fr ../lsdalton;  pacman -R --noconfirm gcc gcc-fortran texinfo guile make cmake icu libxml2 shared-mime-info

ENV PATH="/dalton/dalton/build:${PATH}"
ENV PATH="/lsdalton/lsdalton/build:${PATH}"
ENV PYTHONPATH="/usr/local/lib/python:${PYTHONPATH}"

RUN pacman -Syu --noconfirm python python-numpy python-pytest python-pytest-cov python-pint python-setuptools python-scipy

WORKDIR /pyframe/
RUN pacman -Syu --noconfirm git; git clone https://gitlab.com/FraME-projects/PyFraME.git; cd PyFraME; python setup.py install
RUN pacman -Syu --noconfirm python-pip

