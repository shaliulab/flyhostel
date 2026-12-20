"""
Prepare scenes (make-identogram + auto-annotate-qc) without the slow loops: each faster function gives what the code
it replaces gave (same rows, values, order and index), on random tables with the cases real data has.
"""
import numpy as np
import pandas as pd

from flyhostel.data.human_validation.utils import frame_slices


def tracking_table(rng, n_frames=400, number_of_animals=3, first_frame=0):
    """rows (frame_number, in_frame_index, ...) sorted by frame_number, some frames without rows, some with fewer flies"""
    rows=[]
    for frame_number in range(first_frame, first_frame+n_frames):
        n=number_of_animals if rng.random() > 0.15 else int(rng.integers(0, number_of_animals+2))
        for i in range(n):
            rows.append((frame_number, i))
    df=pd.DataFrame(rows, columns=["frame_number", "in_frame_index"])
    df["x"]=rng.random(len(df))*100
    return df


def test_frame_slices_as_masks():
    rng=np.random.default_rng(0)
    df=tracking_table(rng)
    df.index=df.index*3+7   # an index other than 0..n-1 is kept
    firsts=rng.integers(-20, 420, 200)
    lasts=firsts+rng.integers(-3, 40, 200)
    slices=frame_slices(df, firsts, lasts)
    assert len(slices)==200
    for first, last, got in zip(firsts, lasts, slices):
        expected=df.loc[(df["frame_number"] >= first) & (df["frame_number"] <= last)]
        pd.testing.assert_frame_equal(got, expected)


def test_frame_slices_unsorted_table():
    rng=np.random.default_rng(1)
    df=tracking_table(rng).sample(frac=1, random_state=1)
    for (first, last), got in zip([(10, 30), (0, 0), (500, 600)], frame_slices(df, [10, 0, 500], [30, 0, 600])):
        pd.testing.assert_frame_equal(got, df.loc[(df["frame_number"] >= first) & (df["frame_number"] <= last)])


def test_frame_slices_empty():
    df=pd.DataFrame({"frame_number": np.array([], dtype=np.int64)})
    assert [len(s) for s in frame_slices(df, [0, 5], [3, 9])]==[0, 0]
