"""
Labels the validator gives whole fragments without a box (fragment_labels / fragment_batches of
validator_annotations.db), read by integrate-human-annotations below any box a person saved
"""
import sqlite3

import numpy as np
import pandas as pd

from flyhostel.data.human_validation.cvat import validator_annotations as va

SCHEMA = """
CREATE TABLE boxes (frame_number INTEGER, x0 REAL, y0 REAL, x1 REAL, y1 REAL, label TEXT);
CREATE TABLE frames (frame_number INTEGER PRIMARY KEY, author TEXT, updated REAL, n_boxes INTEGER);
CREATE TABLE fragment_batches (id INTEGER PRIMARY KEY, t REAL, author TEXT, kind TEXT, note TEXT, params TEXT,
                               n INTEGER, undone REAL);
CREATE TABLE fragment_labels (id INTEGER PRIMARY KEY, batch INTEGER, chunk INTEGER, fragment INTEGER,
                              first_frame INTEGER, last_frame INTEGER, label TEXT, priority INTEGER, margin REAL,
                              reason TEXT, author TEXT, t REAL);
"""


def sidecar(folder, batches, labels):
    with sqlite3.connect(folder / va.DB_NAME) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO fragment_batches (id, t, author, kind, undone) VALUES (?, ?, 'me', ?, ?)", batches)
        conn.executemany(
            "INSERT INTO fragment_labels (batch, chunk, fragment, first_frame, last_frame, label, priority, t) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", labels)


def test_no_tables(tmp_path):
    with sqlite3.connect(tmp_path / va.DB_NAME) as conn:
        conn.executescript("CREATE TABLE boxes (frame_number INTEGER); CREATE TABLE frames (frame_number INTEGER);")
    assert va.load_fragment_labels(str(tmp_path)) is None


def test_effective_label(tmp_path):
    sidecar(tmp_path, [(1, 10.0, "solver", None), (2, 20.0, "swap", None), (3, 30.0, "solver", 31.0), (4, 40.0, "solver", None)], [
        (1, 5, 7, 500, 520, "3", 1, 10.0),
        (2, 5, 7, 500, 520, "4", 2, 20.0),     # higher priority wins
        (4, 5, 7, 500, 520, "5", 1, 40.0),     # later but lower priority
        (1, 5, 8, 500, 520, "2", 1, 10.0),
        (3, 5, 8, 500, 520, "6", 1, 30.0),     # undone batch: ignored
        (1, 5, 9, 500, 520, "1", 1, 10.0),
        (4, 5, 9, 500, 520, None, 1, 40.0),    # cleared
    ])
    labels = va.load_fragment_labels(str(tmp_path))
    got = {(int(r.chunk), int(r.fragment)): int(r.local_identity) for r in labels.itertuples()}
    assert got == {(5, 7): 4, (5, 8): 2}


def machine(rows):
    """rows: (frame_number, fragment)"""
    df = pd.DataFrame(rows, columns=["frame_number", "fragment"])
    df["fragment"] = df["fragment"].astype(np.float64)
    df["chunk"] = df["frame_number"] // 100
    return df


def test_select(tmp_path):
    machine_data = machine(
        [(f, 1) for f in range(500, 520)] + [(f, 2) for f in range(500, 520)] + [(f, 3) for f in range(520, 530)]
        + [(f, 4) for f in range(500, 540)] + [(f, 5) for f in range(530, 540)] + [(f, 6) for f in range(540, 550)]
        + [(f, 7) for f in range(545, 550)] + [(f, 8) for f in range(560, 562)]
    )
    identity_tracks = pd.DataFrame({"frame_number": [505], "chunk": [5], "fragment": [1.0], "local_identity": [1]})
    labels = pd.DataFrame([
        # chunk, fragment, first, last, lid, priority, t
        (5, 1, 500, 519, 2, 1, 1.0),   # a person's box on it
        (5, 2, 500, 519, 1, 1, 1.0),   # the person gave 1 to fragment 1 then
        (5, 3, 520, 529, 1, 1, 1.0),   # 1 free after fragment 1 ended: used
        (5, 4, 500, 520, 3, 1, 1.0),   # rows outside the frames it was labelled with
        (5, 5, 530, 539, 9, 1, 1.0),   # no such fly
        (5, 6, 540, 549, 4, 1, 1.0),   # overlaps fragment 7 with the same label, older
        (5, 7, 545, 549, 4, 2, 2.0),
        (5, 8, 560, 561, 5, 2, 2.0),   # 2 rows: mostly a second detection of another fly
    ], columns=["chunk", "fragment", "first_frame", "last_frame", "local_identity", "priority", "t"])
    used = va.select_fragment_labels(labels, identity_tracks, machine_data, 6, folder=str(tmp_path))
    assert sorted(zip(used["fragment"].astype(int), used["local_identity"])) == [(3, 1), (7, 4)]
    applied = pd.read_csv(tmp_path / va.FRAGMENT_LABELS_FILE)
    assert dict(zip(applied["fragment"], applied["why"].fillna(""))) == {
        1: "person", 2: "person_overlap", 3: "", 4: "changed", 5: "label", 6: "overlap", 7: "", 8: "short"}
