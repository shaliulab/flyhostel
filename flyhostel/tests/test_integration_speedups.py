"""The faster steps of integrate-human-annotations give what the code they replaced gave"""
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from flyhostel.data.human_validation.cvat import utils as cvat_utils
from flyhostel.data.human_validation.cvat.contour_utils import contour_boxes, select_by_contour
from flyhostel.data.human_validation.cvat.main import local_identity_as_int


def _annotations(rng, n_frames=300, with_lid=True):
    rows = []
    for frame in rng.choice(np.arange(1000, 5000), n_frames, replace=False):
        n = rng.integers(1, 6)
        ifi = rng.integers(0, 4, n).astype(float)
        ifi[rng.random(n) < 0.3] = np.nan        # missing
        for i in range(n):
            row = {"frame_number": int(frame), "in_frame_index": ifi[i], "x": rng.random()}
            if with_lid:
                row["local_identity"] = float(rng.integers(0, 3)) if rng.random() > 0.2 else np.nan
            rows.append(row)
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


@pytest.mark.parametrize("seed", range(5))
def test_assign_in_frame_indices_as_the_loop(seed):
    rng = np.random.default_rng(seed)
    data = _annotations(rng)
    data = data.loc[~data.duplicated(["frame_number", "local_identity"]) | data["local_identity"].isna()]
    expected = cvat_utils._assign_in_frame_indices_loop(data.copy().reset_index(drop=True), None, ["frame_number", "local_identity"])
    got = cvat_utils.assign_in_frame_indices(data.copy(), 3)
    pd.testing.assert_frame_equal(got, expected, check_exact=True)


def test_assign_in_frame_indices_nothing_to_assign():
    data = pd.DataFrame({"frame_number": [3, 1, 2], "in_frame_index": [0, 0, 0], "local_identity": [1, 2, 3]})
    expected = cvat_utils._assign_in_frame_indices_loop(data.copy(), None, ["frame_number", "local_identity"])
    pd.testing.assert_frame_equal(cvat_utils.assign_in_frame_indices(data.copy(), 3), expected, check_exact=True)


@pytest.mark.parametrize("values, dtype", [
    ([1.0, np.nan, 3.0], "float64"),
    ([1.0, 2.0, 3.0], "int64"),
    ([1, 2, 3], "int64"),
    ([0.0, 7.0, np.nan, 2.0], "float64"),
])
def test_local_identity_as_int(values, dtype):
    series = pd.Series(values)
    expected = pd.DataFrame({"lid": [np.nan if np.isnan(x) else int(x) for x in series]})
    got = pd.DataFrame({"lid": local_identity_as_int(series)})
    assert got["lid"].dtype == dtype
    pd.testing.assert_frame_equal(got, expected, check_exact=True)


def test_select_by_contour_same_with_boxes():
    rng = np.random.default_rng(0)
    for _ in range(200):
        candidates = []
        for _ in range(rng.integers(0, 15)):
            x, y = rng.integers(0, 300, 2)
            w, h = rng.integers(5, 60, 2)
            candidates.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32).reshape(-1, 1, 2))
        x, y = rng.integers(0, 300, 2)
        contour = np.array([[x, y], [x + 40, y], [x + 40, y + 40], [x, y + 40]], dtype=np.int32).reshape(-1, 1, 2)
        expected = select_by_contour(contour, candidates)
        got = select_by_contour(contour, candidates, candidate_boxes=contour_boxes(candidates))
        assert repr(got) == repr(expected)


@pytest.fixture
def roi_db(tmp_path):
    dbfile = os.path.join(tmp_path, "test.db")
    rng = np.random.default_rng(0)
    with sqlite3.connect(dbfile) as conn:
        conn.execute("CREATE TABLE ROI_0 (id INTEGER PRIMARY KEY AUTOINCREMENT, frame_number int(11), in_frame_index int(2), "
                     "x real(10), fragment int(3), class_name char(10), empty int(3))")
        conn.execute("CREATE INDEX roi0_fn ON ROI_0 (frame_number)")
        rows = []
        for frame in rng.permutation(np.arange(100, 2100)):   # inserted out of order: rowid is not frame order
            for i in range(3):
                fragment = None if (frame > 1500 and rng.random() < 0.1) else int(rng.integers(0, 50))
                class_name = None if rng.random() < 0.5 else "fly"
                rows.append((int(frame), i, float(rng.random()), fragment, class_name, None))
        conn.executemany("INSERT INTO ROI_0 (frame_number, in_frame_index, x, fragment, class_name, empty) VALUES (?, ?, ?, ?, ?, ?)", rows)
    return dbfile


@pytest.mark.parametrize("first, last", [(100, 2100), (0, 10**6), (1400, 1600), (200, 900)])
def test_read_table_by_frames_as_read_sql_query(roi_db, first, last):
    with sqlite3.connect(roi_db) as conn:
        expected = pd.read_sql_query(f"SELECT * FROM ROI_0 WHERE frame_number >= {first} AND frame_number < {last};", conn)
    got = cvat_utils.read_table_by_frames(roi_db, "ROI_0", first, last, n_jobs=4)
    pd.testing.assert_frame_equal(got, expected, check_exact=True)
