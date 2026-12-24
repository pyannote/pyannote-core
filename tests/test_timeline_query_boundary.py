from pyannote.core import Segment, Timeline


def test_overlapping_includes_all_segments_starting_at_query():
    segments = [Segment(0, 1), Segment(1, 2), Segment(1, 3)]
    timeline = Timeline(segments)

    assert timeline.overlapping(1) == segments
    assert timeline.overlapping(2) == segments[1:]


def test_overlapping_does_not_round_query_to_segment_precision():
    Segment.set_precision(2)
    try:
        timeline = Timeline([Segment(1, 2)])
        assert timeline.overlapping(0.999) == []
        assert timeline.overlapping(1.001) == [Segment(1, 2)]
    finally:
        Segment.set_precision(None)
