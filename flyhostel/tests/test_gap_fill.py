"""
Short identity gaps filled by interpolation after the integration (flyhostel/data/human_validation/cvat/gap_fill.py)
"""
import os

import numpy as np
import pandas as pd

from flyhostel.data.human_validation.cvat import gap_fill
from flyhostel.data.human_validation.cvat import integration_checks as checks

CHUNKSIZE = 100


def integrated(rows):
    """rows: (frame_number, in_frame_index, identity, local_identity, x, y) -> a table as annotate_identity gives it"""
    df = pd.DataFrame(rows, columns=["frame_number", "in_frame_index", "identity", "local_identity", "x", "y"])
    out = pd.DataFrame({
        "frame_number": df["frame_number"].astype(np.int64),
        "x": df["x"].astype(np.float64), "y": df["y"].astype(np.float64),
        "fragment": df["identity"].astype(np.float64) * 10,
        "chunk": (df["frame_number"] // CHUNKSIZE).astype(np.float64),
        "local_identity": df["local_identity"].astype(np.float64),
        "is_a_crossing": False,
        "validated": 1.0,
        "in_frame_index": df["in_frame_index"].astype(np.float64),
        "modified": 0.0,
        "class_name": "undefined",
        "frame_validated": True,
        "frame_idx": (df["frame_number"] % CHUNKSIZE).astype(np.int64),
        "identity": df["identity"].astype(np.float64),
    })
    return out.sort_values(["frame_number", "in_frame_index"]).reset_index(drop=True)


def walk(identity, frames, x0, y0, dx=2.0, local_identity=None, skip=()):
    lid = identity if local_identity is None else local_identity
    return [(f, identity - 1, identity, lid, x0 + dx * (f - frames[0]), y0) for f in frames if f not in skip]


def test_short_gap_is_interpolated(tmp_path):
    rows = walk(1, range(10, 20), 100, 100, skip={13, 14}) + walk(2, range(10, 20), 500, 500)
    out = integrated(rows)
    filled, gaps = gap_fill.fill_short_gaps(out, 2, CHUNKSIZE, folder=str(tmp_path))
    assert len(gaps) == 1 and int(gaps["frames"].iloc[0]) == 2
    new = filled.loc[filled["validated"] == gap_fill.INTERPOLATED]
    assert sorted(new["frame_number"]) == [13, 14]
    assert np.allclose(new.sort_values("frame_number")["x"], [106, 108])
    assert (new["class_name"] == "interpolated").all() and new["fragment"].isna().all()
    assert (new["identity"] == 1).all() and (new["local_identity"] == 1).all()
    # next free in_frame_index of the frame (fly 2 has 1)
    assert (new["in_frame_index"] == 2).all()
    assert not filled.duplicated(["frame_number", "in_frame_index"]).any()
    assert list(filled.dtypes) == list(out.dtypes)
    assert filled["frame_number"].is_monotonic_increasing
    assert os.path.exists(tmp_path / gap_fill.GAPS_FILE)
    # the checks count them and no longer see a missing fly
    result = checks.run_checks(filled[["frame_number", "in_frame_index", "local_identity", "identity", "validated"]],
                               filled[["frame_number", "in_frame_index", "fragment"]], 2, CHUNKSIZE)
    assert result["missing"].empty and result["interpolated"] == 2
    assert "Short gaps filled: 2" in result["summary"]


def test_nothing_to_fill_returns_the_same_table(tmp_path):
    out = integrated(walk(1, range(10, 20), 100, 100) + walk(2, range(10, 20), 500, 500))
    filled, gaps = gap_fill.fill_short_gaps(out, 2, CHUNKSIZE, folder=str(tmp_path))
    assert filled is out and gaps.empty
    result = checks.run_checks(out[["frame_number", "in_frame_index", "local_identity", "identity", "validated"]],
                               out[["frame_number", "in_frame_index", "fragment"]], 2, CHUNKSIZE)
    assert "Short gaps" not in result["summary"]


def test_gaps_left_as_they_are():
    rows = (
        walk(1, range(10, 20), 100, 100, skip={12, 13, 14, 15})          # 4 frames: too long
        + walk(2, range(10, 20), 500, 500, dx=20, skip={12})               # 40 px step: ok
        + walk(3, range(10, 20), 900, 900, dx=40, skip={12, 13})          # 120 px step: too far
        + walk(4, range(95, 105), 1300, 1300, skip={100})                  # across a chunk boundary
        + walk(5, range(10, 20), 1700, 1700, skip={15})
        + [(f, 9, 6, 6, 1710.0 + 2 * (f - 10), 1700.0) for f in range(10, 20)]   # fly 6 right next to fly 5
        + walk(7, range(10, 14), 2100, 2100, local_identity=7) + walk(7, range(15, 20), 2110, 2100, local_identity=8)
    )
    out = integrated(rows)
    filled, gaps = gap_fill.fill_short_gaps(out, 7, CHUNKSIZE)
    assert list(gaps["identity"]) == [2]
    new = filled.loc[filled["validated"] == gap_fill.INTERPOLATED]
    assert list(new["frame_number"]) == [12] and np.isclose(new["x"].iloc[0], 540)


def test_identity_twice_in_a_frame_is_not_a_gap():
    rows = walk(1, range(10, 20), 100, 100, skip={13}) + [(12, 5, 1, 1, 300.0, 300.0)] + walk(2, range(10, 20), 500, 500)
    out = integrated(rows)
    filled, gaps = gap_fill.fill_short_gaps(out, 2, CHUNKSIZE)
    assert gaps.empty and filled is out


def test_single_fly_untouched():
    out = integrated(walk(1, range(10, 20), 100, 100, skip={13}))
    filled, gaps = gap_fill.fill_short_gaps(out, 1, CHUNKSIZE)
    assert filled is out and gaps.empty
