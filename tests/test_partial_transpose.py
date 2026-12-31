"""
Unit tests for QuTiP partial transpose functions.
"""

import numpy as np
import pytest

from qutip import Qobj, partial_transpose, tensor, rand_dm, basis
from qutip.partial_transpose import _partial_transpose_reference


def test_partial_transpose_bipartite():
    """partial transpose of bipartite systems"""

    rho = Qobj(np.arange(16).reshape(4, 4), dims=[[2, 2], [2, 2]])

    # no transpose
    rho_pt = partial_transpose(rho, [0, 0])
    assert (np.abs(np.max(rho_pt.full() - rho.full())) < 1e-12)

    # partial transpose subsystem 1
    rho_pt = partial_transpose(rho, [1, 0])
    rho_pt_expected = np.array([[0, 1,  8,  9],
                                [4, 5, 12, 13],
                                [2, 3, 10, 11],
                                [6, 7, 14, 15]])
    assert (np.abs(np.max(rho_pt.full() - rho_pt_expected)) < 1e-12)

    # partial transpose subsystem 2
    rho_pt = partial_transpose(rho, [0, 1])
    rho_pt_expected = np.array([[0, 4, 2, 6],
                                [1, 5, 3, 7],
                                [8, 12, 10, 14],
                                [9, 13, 11, 15]])
    assert (np.abs(np.max(rho_pt.full() - rho_pt_expected)) < 1e-12)

    # full transpose
    rho_pt = partial_transpose(rho, [1, 1])
    assert (np.abs(np.max(rho_pt.full() - rho.trans().full())) < 1e-12)


def test_partial_transpose_comparison(random_generator):
    """partial transpose: comparing sparse and dense implementations"""

    N = 10
    rho = tensor(
        rand_dm(N, density=0.5, seed=random_generator),
        rand_dm(N, density=0.5, seed=random_generator),
    )

    # partial transpose of system 1
    rho_pt1 = partial_transpose(rho, [1, 0], method="dense")
    rho_pt2 = partial_transpose(rho, [1, 0], method="sparse")
    assert np.max(np.abs(rho_pt1.full() - rho_pt2.full())) < 1e-12

    # partial transpose of system 2
    rho_pt1 = partial_transpose(rho, [0, 1], method="dense")
    rho_pt2 = partial_transpose(rho, [0, 1], method="sparse")
    assert np.max(np.abs(rho_pt1.full() - rho_pt2.full())) < 1e-12


def test_partial_transpose_randomized(random_generator):
    """partial transpose: randomized tests on tripartite system"""

    rho = tensor(rand_dm(2, density=1, seed=random_generator),
                 rand_dm(2, density=1, seed=random_generator),
                 rand_dm(2, density=1, seed=random_generator))

    mask = random_generator.integers(2, size=3)

    rho_pt_ref = _partial_transpose_reference(rho, mask)

    rho_pt1 = partial_transpose(rho, mask, method="dense")
    assert np.max(np.abs(rho_pt1.full() - rho_pt_ref.full())) < 1e-12

    rho_pt2 = partial_transpose(rho, mask, method="sparse")
    assert np.max(np.abs(rho_pt2.full() - rho_pt_ref.full())) < 1e-12


@pytest.mark.parametrize("method", ["dense", "sparse"])
def test_partial_transpose_nonsquare(method):
    """partial transpose swaps left/right dims cleanly for rectangular ops."""
    A = Qobj(np.arange(1, 7, dtype=complex).reshape(2, 3))
    B = Qobj(np.arange(1, 21, dtype=complex).reshape(4, 5))
    AB = tensor(A, B)

    pt_A = partial_transpose(AB, [1, 0], method=method)
    assert pt_A == tensor(A.trans(), B)
    assert pt_A == _partial_transpose_reference(AB, [1, 0])

    pt_B = partial_transpose(AB, [0, 1], method=method)
    assert pt_B == tensor(A, B.trans())
    assert pt_B == _partial_transpose_reference(AB, [0, 1])


def test_partial_transpose_validation():
    ket = tensor(basis(2, 0), basis(2, 1))
    with pytest.raises(ValueError, match="operator"):
        partial_transpose(ket, [1, 0])

    rho = tensor(rand_dm(2), rand_dm(2))
    with pytest.raises(ValueError, match="Length"):
        partial_transpose(rho, [1])
    with pytest.raises(ValueError, match="0/False or 1/True"):
        partial_transpose(rho, [2, 0])
    with pytest.raises(ValueError, match="Unknown method"):
        partial_transpose(rho, [1, 0], method="invalid")
