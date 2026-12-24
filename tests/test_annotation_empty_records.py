import pandas as pd
import pytest

from pyannote.core import Annotation, Segment


@pytest.mark.parametrize("as_dataframe", [False, True])
def test_bulk_annotation_drops_empty_segments_like_track_assignment(as_dataframe):
    records = [
        (Segment(0, 1), "a", "speech"),
        (Segment(1, 1), "b", "empty"),
        (Segment(3, 2), "c", "reversed"),
    ]
    expected = Annotation(uri="recording")
    for segment, track, label in records:
        expected[segment, track] = label

    if as_dataframe:
        df = pd.DataFrame(records, columns=["segment", "track", "label"])
        actual = Annotation.from_df(df, uri="recording")
    else:
        actual = Annotation.from_records(iter(records), uri="recording")

    assert list(actual.itertracks(yield_label=True)) == list(
        expected.itertracks(yield_label=True)
    )
    assert actual.labels() == expected.labels()
    assert actual.to_rttm() == expected.to_rttm()
