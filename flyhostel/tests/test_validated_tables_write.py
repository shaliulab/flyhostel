"""save-human-annotations' writers (cvat/sqlite3.py) give the tables pandas' to_sql gave before:
same schema, same values with the same storage classes, the old table replaced, small chunks too;
without the indexes nothing used (item 167): ROI0_val_fn, id_val_fn and the ix_<table>_id of to_sql."""
import os
import sqlite3
import tempfile
import unittest

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from flyhostel.data.human_validation.cvat import sqlite3 as writers


def _roi0(n, seed=0, start=1000):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "frame_number": np.arange(start, start + n, dtype=np.int64),
        "in_frame_index": rng.integers(0, 3, n).astype(float),
        "x": rng.random(n) * 100,
        "y": rng.random(n) * 100,
        "fragment": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 50, n)).astype(float),
        "modified": rng.integers(0, 2, n).astype(float),
        "class_name": np.where(rng.random(n) < 0.2, None, "fly").astype(object),
        "validated": np.where(rng.random(n) < 0.1, np.nan, 1.0),
        "chunk": np.arange(start, start + n, dtype=np.int64) // 100,
        "frame_idx": np.arange(start, start + n, dtype=np.int64) % 100,
    })
    return df.iloc[n // 10:]          # a slice, as save_human_annotations gives (index not starting at 0)


def _identity(n, seed=1, start=1000):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "frame_number": np.arange(start, start + n, dtype=np.int64),
        "in_frame_index": rng.integers(0, 3, n).astype(float),
        "local_identity": rng.integers(0, 6, n).astype(np.int32),
        "identity": rng.integers(0, 6, n).astype(np.int32),
        "validated": np.where(rng.random(n) < 0.1, np.nan, 1.0),
    }).iloc[3:]


def _old_writers(roi0, identity, concatenation, dbfile):
    """The writers as they were (pandas to_sql through SQLAlchemy, one list of dicts)"""
    engine = create_engine(f"sqlite:///{dbfile}")
    roi0["area"] = 0
    roi0.to_sql("ROI_0_VAL", con=engine, if_exists="replace", index=True, index_label="id")
    identity.to_sql("IDENTITY_VAL", con=engine, if_exists="replace", index=True, index_label="id")
    concatenation.to_sql("CONCATENATION_VAL", con=engine, if_exists="replace", index=True, index_label="id")
    with sqlite3.connect(dbfile) as conn:
        conn.execute("CREATE INDEX ROI0_val_fn ON ROI_0_VAL (frame_number);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_roi_0_val_frame_index ON ROI_0_VAL (frame_number, in_frame_index);")
        conn.execute("CREATE INDEX id_val_fn ON IDENTITY_VAL (frame_number);")
        conn.execute("CREATE INDEX id_val_lid ON IDENTITY_VAL (local_identity);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_identity_val_frame_index_identity ON IDENTITY_VAL (frame_number, in_frame_index, identity);")
    conn.close()


# indexes the old writers made that the writers no longer make (item 167)
DROPPED = {"ROI0_val_fn", "id_val_fn", "ix_ROI_0_VAL_id", "ix_IDENTITY_VAL_id", "ix_CONCATENATION_VAL_id"}


def _new_writers(roi0, identity, concatenation, dbfile):
    writers.write_validated_roi0(roi0, dbfile)
    writers.write_validated_identity(identity, dbfile)
    writers.write_validated_concatenation(concatenation, dbfile)


def _dump(dbfile):
    with sqlite3.connect(dbfile) as conn:
        schema = sorted(conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master").fetchall())
        tables = {}
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
            columns = [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')]
            select = ", ".join(["rowid"] + [f'"{c}", typeof("{c}")' for c in columns])
            tables[table] = conn.execute(f'SELECT {select} FROM "{table}" ORDER BY rowid').fetchall()
        check = conn.execute("PRAGMA integrity_check").fetchone()[0]
    conn.close()
    return schema, tables, check


class ValidatedTablesWrite(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.chunksize = writers.CHUNKSIZE
        self.addCleanup(setattr, writers, "CHUNKSIZE", self.chunksize)

    def _db(self, name):
        path = os.path.join(self.folder.name, name)
        with sqlite3.connect(path) as conn:      # a table of the experiment that must stay as it is
            conn.execute("CREATE TABLE METADATA (field TEXT, value TEXT)")
            conn.execute("INSERT INTO METADATA VALUES ('chunksize', '100')")
        conn.close()
        return path

    def _both(self, rounds):
        old, new = self._db("old.db"), self._db("new.db")
        for n, start in rounds:      # each round replaces the tables of the round before
            roi0, identity = _roi0(n, start=start), _identity(n, start=start)
            concatenation = pd.DataFrame({"chunk": [1, 1, 2], "identity": [1, 2, 1], "local_identity": [2, 1, 1]})
            _old_writers(roi0.copy(), identity.copy(), concatenation.copy(), old)
            _new_writers(roi0.copy(), identity.copy(), concatenation.copy(), new)
        old_dump, new_dump = _dump(old), _dump(new)
        self.assertEqual(old_dump[2], "ok")
        self.assertEqual(new_dump[2], "ok")
        old_names = {row[1] for row in old_dump[0]}
        self.assertTrue(DROPPED <= old_names)
        self.assertFalse(DROPPED & {row[1] for row in new_dump[0]})
        self.assertEqual([row for row in old_dump[0] if row[1] not in DROPPED], new_dump[0])
        self.assertEqual(old_dump[1], new_dump[1])
        return new_dump

    def test_same_tables(self):
        dump = self._both([(5000, 1000)])
        self.assertEqual(len(dump[1]["ROI_0_VAL"]), 4500)

    def test_replaced_in_chunks(self):
        writers.CHUNKSIZE = 777          # several executemany, a last one shorter
        dump = self._both([(5000, 1000), (2000, 3000)])
        self.assertEqual(len(dump[1]["IDENTITY_VAL"]), 1997)

    def test_empty(self):
        self._both([(3000, 0), (0, 0)])


if __name__ == "__main__":
    unittest.main()
