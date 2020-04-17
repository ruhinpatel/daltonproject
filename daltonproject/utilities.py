#  Dalton Project: A Python platform for molecular- and electronic-structure
#  simulations of complex systems
#
#  Copyright (C)  The Dalton Project Developers.
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
#  Contact information can be found on our website: https://www.daltonproject.org/

import contextlib
import hashlib
import os
import platform
import subprocess as sp
from typing import Generator, List, Tuple

import parse


@contextlib.contextmanager
def chdir(path: str) -> Generator:
    """Change directory with-statement context."""
    old_cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


def run(command: List[str]) -> Tuple[str, str, int]:
    """Run a command.

    Args:
        command: Commands with arguments given as a list of strings.

    Returns:
        Standard output, standard error, and return code.
    """
    if not isinstance(command, list):
        raise TypeError(f'Expected list, {type(command).__name__} found.')
    for i, item in enumerate(command):
        if not isinstance(item, str):
            raise TypeError(f'List item {i}: expected str instance, {type(command).__name__} found.')
    result = sp.run(command, stdout=sp.PIPE, stderr=sp.PIPE, encoding='utf-8')
    return result.stdout, result.stderr, result.returncode


def unique_filename(strings: List[str]) -> str:
    """Create a unique filename based on a list of strings.

    Args:
        strings: List of strings.

    Returns:
        Unique filename.
    """
    if not isinstance(strings, list):
        raise TypeError(f'Expected list, {type(strings).__name__} found.')
    for i, string in enumerate(strings):
        if not isinstance(string, str):
            raise TypeError(f'List item {i}: expected str instance, {type(string).__name__} found.')
    return hashlib.sha1(''.join(strings).encode('utf-8')).hexdigest()


def num_numa_nodes() -> int:
    """Number of NUMA nodes.

    Only works on Linux (and possibly MacOS).
    """
    if platform.system() == 'Windows':
        command = ['systeminfo']
        parse_string = 'Processor(s): {num_numa_nodes:>d} Processor(s) Installed'
    else:
        command = ['lscpu']
        parse_string = 'NUMA node(s): {num_numa_nodes:>d}'
    stdout, stderr, return_code = run(command)
    if return_code != 0:
        raise Exception(f'Failed attempt to run {command}. Error message:\n{stderr}')
    result = parse.search(parse_string, stdout)
    if result is None:
        raise Exception('Unable to detect number of NUMA nodes.')
    return result.named['num_numa_nodes']
