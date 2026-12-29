"""Distance lower bounds from live cylinder centre lines."""
import numpy as np
import pytest

from scripts.parallel_clearance import bounds, segment_distance


def test_parallel_overlap_end_gap_and_side_by_side():
    u = np.array([[1., 0., 0.]] * 3)
    d = np.array([[.64, 0., 0.], [.10, 0., .12], [.0, 0., .08]])
    capsule, flat = bounds(d, u, -u, .525, .0525)
    assert capsule == pytest.approx([.01, .015, -.025])
    assert flat == pytest.approx([.115, .015, -.025])


def test_skew_finite_segments_have_interior_and_endpoint_minima():
    u = np.array([[1., 0., 0.]] * 3)
    v = np.array([[0., 1., 0.]] * 3)
    d = np.array([[-.03, .1, .7], [2., 0., .0], [2., 2., .0]])
    expected = [0.7, 1., np.sqrt(2.)]
    for a, b, c in ((d, u, v), (-d, v, u)):
        assert segment_distance(a, b, c, 1.) == pytest.approx(expected)
