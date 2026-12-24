import numpy as np
import pytest

from pyannote.core import Annotation, Segment


def _overlaps():
    annotation = Annotation()
    annotation[Segment(0, 3)] = "A"
    annotation[Segment(1, 4)] = "B"
    annotation[Segment(3.5, 5)] = "C"
    return annotation


@pytest.mark.parametrize("labels", [[], (), iter([]), np.array([], dtype=str)])
def test_get_overlap_with_an_explicit_empty_filter(labels):
    annotation = _overlaps()
    assert list(annotation.get_overlap(labels=labels)) == []
    assert list(annotation.get_overlap()) == [Segment(1, 3), Segment(3.5, 4)]


def test_get_overlap_accepts_numpy_label_arrays():
    annotation = _overlaps()
    assert list(annotation.get_overlap(labels=np.array(["A", "B"]))) == [Segment(1, 3)]
