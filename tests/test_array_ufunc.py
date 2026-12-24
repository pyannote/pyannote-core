import numpy as np
import pytest

from pyannote.core import SlidingWindow, SlidingWindowFeature


@pytest.fixture
def feature():
    data = np.array([[1.25, 2.5], [-3.75, 4.0]])
    return SlidingWindowFeature(data, SlidingWindow(), labels=["a", "b"])


def test_ufunc_returns_explicit_ndarray_output(feature):
    out = np.empty_like(feature.data)

    result = np.add(feature, 2.0, out=out)

    assert result is out
    np.testing.assert_array_equal(out, feature.data + 2.0)


def test_ufunc_returns_explicit_feature_output(feature):
    out = SlidingWindowFeature(
        np.empty_like(feature.data), SlidingWindow(start=3.0), labels=["x", "y"]
    )

    result = np.add(feature, 2.0, out=out)

    assert result is out
    np.testing.assert_array_equal(out.data, feature.data + 2.0)


def test_ufunc_in_place_preserves_feature_identity(feature):
    original = feature
    expected = feature.data + 2.0

    feature += 2.0

    assert feature is original
    np.testing.assert_array_equal(feature.data, expected)


@pytest.mark.parametrize("output_index", [0, 1])
@pytest.mark.parametrize("as_feature", [False, True])
def test_multi_output_ufunc_accepts_partial_out(feature, output_index, as_feature):
    expected = np.modf(feature.data)
    out = np.empty_like(feature.data)
    if as_feature:
        out = SlidingWindowFeature(out, SlidingWindow(start=3.0), labels=["x", "y"])

    destinations = [None, None]
    destinations[output_index] = out
    result = np.modf(feature, out=tuple(destinations))

    assert result[output_index] is out
    np.testing.assert_array_equal(np.asarray(out), expected[output_index])
    computed = result[1 - output_index]
    assert computed.sliding_window is feature.sliding_window
    assert computed.labels is feature.labels
    np.testing.assert_array_equal(computed.data, expected[1 - output_index])


def test_multi_output_ufunc_returns_both_explicit_destinations(feature):
    first = np.empty_like(feature.data)
    second = SlidingWindowFeature(np.empty_like(feature.data), SlidingWindow())
    expected = np.modf(feature.data)

    frac, integer = np.modf(feature, out=(first, second))

    assert frac is first
    assert integer is second
    np.testing.assert_array_equal(first, expected[0])
    np.testing.assert_array_equal(second.data, expected[1])


def test_ufunc_reduce_returns_explicit_output(feature):
    out = np.empty(feature.data.shape[1])
    result = np.add.reduce(feature, axis=0, out=out)

    assert result is out
    np.testing.assert_array_equal(out, np.add.reduce(feature.data, axis=0))


def test_ufunc_without_out_preserves_metadata(feature):
    single = np.add(feature, 2.0)
    frac, integer = np.modf(feature)

    for result in (single, frac, integer):
        assert result.sliding_window is feature.sliding_window
        assert result.labels is feature.labels
    np.testing.assert_array_equal(single.data, feature.data + 2.0)
    expected_frac, expected_integer = np.modf(feature.data)
    np.testing.assert_array_equal(frac.data, expected_frac)
    np.testing.assert_array_equal(integer.data, expected_integer)


def test_ufunc_at_returns_none_and_updates_values(feature):
    expected = feature.data.copy()
    np.add.at(expected, 0, 2.0)

    assert np.add.at(feature, 0, 2.0) is None
    np.testing.assert_array_equal(feature.data, expected)
