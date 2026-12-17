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

"""Generation of weight vectors on the unit simplex."""

from __future__ import annotations

import math
from itertools import chain, combinations

import numpy as np


def simplex_grid(num_objectives: int, num_points_per_axis: int) -> np.ndarray:
    """Generate an equidistant grid of weight vectors on the unit simplex.

    The grid, known in the multi-objective literature as the Das-Dennis (or uniform
    simplex-lattice) design, contains every vector whose entries are multiples of
    ``1 / (num_points_per_axis - 1)``, are non-negative, and sum to one. That literature is
    parameterized by the number of divisions ``H``, which equals ``num_points_per_axis - 1``
    here. The vertices of the simplex (for example ``[1, 0, 0]``) are included. Row sums equal
    one only up to floating-point rounding (for example ``0.1 + 0.2 + 0.7``), so compare them
    with a tolerance rather than with ``==``.

    Rows are produced directly from integer compositions ("stars and bars"), so only the
    returned rows are ever built. The rows are in lexicographic ascending order, which is
    guaranteed so that results of a sweep can be matched to the rows of the grid.

    The number of rows grows quickly with both arguments. Check ``math.comb(n + M - 1, M - 1)``
    before calling with a large ``M`` or ``num_points_per_axis``: for example ``M = 10`` and
    ``num_points_per_axis = 100`` need about 4e12 rows and fail with a ``MemoryError``. Peak
    memory is several times the size of the returned array, because a few arrays of the same
    shape are alive at once while the rows are built.

    Args:
        num_objectives: Number of objectives ``M``, the length of each weight vector. Must be at
            least 1.
        num_points_per_axis: Number of distinct values each weight can take, ``0, 1/n, ..., 1``
            with ``n = num_points_per_axis - 1``. Must be at least 2.

    Returns:
        Array of shape ``(N, M)`` where each row is a weight vector and
        ``N = comb(n + M - 1, M - 1)``. For example, ``M = 3`` and ``num_points_per_axis = 3``
        give ``N = 6`` rows.

    Raises:
        TypeError: If ``num_objectives`` or ``num_points_per_axis`` is not an integer.
        ValueError: If ``num_objectives`` is less than 1 or ``num_points_per_axis`` is less
            than 2.

    Examples:
        >>> from qiskit_addon_opt_mapper.utils.scalarization import simplex_grid
        >>> simplex_grid(2, 3).tolist()
        [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]
    """
    num_objectives = _as_int(num_objectives, "num_objectives", minimum=1)
    num_points_per_axis = _as_int(num_points_per_axis, "num_points_per_axis", minimum=2)

    divisions = num_points_per_axis - 1
    num_bars = num_objectives - 1
    num_rows = math.comb(divisions + num_bars, num_bars)
    bar_positions = np.fromiter(
        chain.from_iterable(combinations(range(divisions + num_bars), num_bars)),
        dtype=np.int64,
        count=num_rows * num_bars,
    ).reshape(num_rows, num_bars)
    compositions = np.diff(bar_positions, axis=1, prepend=-1, append=divisions + num_bars) - 1
    return compositions / divisions


def random_uniform_simplex(
    num_objectives: int,
    num_samples: int,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample weight vectors uniformly at random from the unit simplex.

    Samples are drawn from the Dirichlet distribution with all parameters equal to one, which
    is the uniform distribution on the simplex.

    Args:
        num_objectives: Number of objectives ``M``, the length of each weight vector. Must be at
            least 1.
        num_samples: Number of weight vectors to draw. Must be at least 1.
        seed: Seed for reproducible results. Either an integer, a ``numpy.random.Generator``
            (which is advanced by this call), or ``None`` for fresh entropy.

    Returns:
        Array of shape ``(num_samples, M)``. Entries are non-negative and each row sums to one
        up to floating-point rounding.

    Raises:
        TypeError: If ``num_objectives`` or ``num_samples`` is not an integer.
        ValueError: If ``num_objectives`` or ``num_samples`` is less than 1.

    Examples:
        >>> import numpy as np
        >>> from qiskit_addon_opt_mapper.utils.scalarization import random_uniform_simplex
        >>> weights = random_uniform_simplex(3, 4, seed=0)
        >>> weights.shape
        (4, 3)
        >>> bool(np.allclose(weights.sum(axis=1), 1.0))
        True
    """
    num_objectives = _as_int(num_objectives, "num_objectives", minimum=1)
    num_samples = _as_int(num_samples, "num_samples", minimum=1)

    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(num_objectives), size=num_samples)


def _as_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}.")
    return int(value)
