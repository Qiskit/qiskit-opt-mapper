# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Pytest configuration shared by the whole repository."""

from qiskit_addon_opt_mapper.optionals import HAS_NUMBA

collect_ignore = []
if not HAS_NUMBA:
    # Doctest collection imports every module, and this one imports numba at the top.
    collect_ignore.append("qiskit_addon_opt_mapper/metrics/_hypervolume_numba.py")
