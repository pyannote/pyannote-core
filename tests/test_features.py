import numpy as np
import pytest

from pyannote.core import Segment, SlidingWindow, SlidingWindowFeature


@pytest.fixture
def features():
    data = np.arange(20).reshape(2, 10).T
    window = SlidingWindow(start=0.0, step=1.0, duration=2.0)
    return SlidingWindowFeature(data, window)


@pytest.fixture
def one_feature():
    return SlidingWindowFeature(np.array([[[0, 0, 0]], [[1, 1, 1]]]), SlidingWindow())


@pytest.fixture
def segment():
    return Segment(3.3, 6.7)


def test_crop_loose(features, segment):
    actual = features.crop(segment, mode="loose")
    expected = np.array([[2, 3, 4, 5, 6], [12, 13, 14, 15, 16]]).T
    np.testing.assert_array_equal(expected, actual)


def test_crop_strict(features, segment):
    actual = features.crop(segment, mode="strict")
    expected = np.array(
        [
            [
                4,
            ],
            [
                14,
            ],
        ]
    ).T
    np.testing.assert_array_equal(expected, actual)


def test_strict_crop_recovers_its_own_frames():
    window = SlidingWindow(duration=1.28, step=1.28)
    # Rounding the inferred end down (2) or the start up (469) loses the frame.
    for index in (2, 469):
        assert window.crop(window[index], mode="strict").tolist() == [index]


def test_fixed_strict_crop_does_not_shift_features():
    window = SlidingWindow(duration=1.28, step=1.28)
    features = SlidingWindowFeature(np.arange(500)[:, None], window)
    cropped = features.crop(window[469], mode="strict", fixed=window.duration)
    np.testing.assert_array_equal(cropped, [[469]])


def test_strict_crop_excludes_partial_frames():
    window = SlidingWindow(duration=0.025, step=0.01)
    frame = window[12]
    for focus in (
        Segment(np.nextafter(frame.start, np.inf), frame.end),
        Segment(frame.start, np.nextafter(frame.end, -np.inf)),
    ):
        assert window.crop(focus, mode="strict").size == 0


def test_strict_crop_respects_rounded_frame_boundaries(monkeypatch):
    monkeypatch.setattr("pyannote.core.segment.AUTO_ROUND_TIME", True)
    monkeypatch.setattr("pyannote.core.segment.SEGMENT_PRECISION", 0.001)
    window = SlidingWindow(start=0.7, duration=0.03, step=0.0002)
    # Five frames share the same timestamps at millisecond precision.
    focus = window[5]
    assert window.crop(focus, mode="strict").tolist() == [3, 4, 5, 6, 7]


def test_crop_center(features, segment):
    actual = features.crop(segment, mode="center")
    expected = np.array([[2, 3, 4, 5, 6], [12, 13, 14, 15, 16]]).T
    np.testing.assert_array_equal(expected, actual)


def test_crop_fixed(features, segment):
    actual = features.crop(segment, mode="center", fixed=4.0)
    expected = np.array([[2, 3, 4, 5], [12, 13, 14, 15]]).T
    np.testing.assert_array_equal(expected, actual)


def test_crop_out_of_bounds(features):
    segment = Segment(-6, -1)
    actual = features.crop(segment, mode="strict")
    expected = np.empty((0, 2))
    np.testing.assert_array_equal(expected, actual)


def test_crop_fixed_out_of_bounds(features):
    segment = Segment(-2, 6.7)
    actual = features.crop(segment, mode="center", fixed=8.7)
    expected = np.array(
        [[0, 0, 0, 0, 1, 2, 3, 4, 5], [10, 10, 10, 10, 11, 12, 13, 14, 15]]
    ).T
    np.testing.assert_array_equal(expected, actual)


def test_repr_png(features):
    pytest.importorskip("IPython")
    pytest.importorskip("matplotlib")
    expected = b"\x89PNG"
    actual = features._repr_png_()[:4]
    assert expected == actual


def test_repr_png_one_feature(one_feature):
    pytest.importorskip("IPython")
    pytest.importorskip("matplotlib")
    expected = b"\x89PNG"
    actual = one_feature._repr_png_()[:4]
    assert expected == actual
