"""
Checks of every integration (flyhostel/data/human_validation/cvat/integration_checks.py):
one identity per fragment (save-human-annotations refuses to write) and every fly in every frame (warning),
and check-human-annotations, which runs them read-only.
"""
import hashlib
import json
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from flyhostel.data.human_validation.cvat import integration_checks as checks
from flyhostel.tests import synthetic_experiment as synthetic

CHUNKSIZE = 100


def tables(rows):
    """rows: (frame_number, in_frame_index, local_identity, identity, fragment)"""
    df = pd.DataFrame(rows, columns=["frame_number", "in_frame_index", "local_identity", "identity", "fragment"])
    return df[["frame_number", "in_frame_index", "local_identity", "identity"]], df[["frame_number", "in_frame_index", "fragment"]]


def two_flies(frames, fragments=(1.0, 2.0)):
    return [(f, i, i + 1, i + 1, fragments[i]) for f in frames for i in range(2)]


def test_no_conflicts():
    identity, roi0 = tables(two_flies(range(0, 200)))
    assert checks.fragment_identity_conflicts(identity, roi0, CHUNKSIZE).empty


def test_fragment_with_two_identities():
    rows = two_flies(range(0, 50))
    # frames 20-22: the box of fly 2 was given fragment 1 (human annotation joined to the wrong blob)
    rows = [(f, i, lid, idn, 1.0 if 20 <= f <= 22 else frag) for f, i, lid, idn, frag in rows]
    identity, roi0 = tables(rows)
    out = checks.fragment_identity_conflicts(identity, roi0, CHUNKSIZE)
    assert out[["chunk", "fragment"]].drop_duplicates().values.tolist() == [[0, 1.0]]
    minority = out.loc[~out["majority"]].iloc[0]
    assert minority["local_identity"] == 2
    assert minority["frames"] == "20 21 22"
    assert out.loc[out["majority"], "local_identity"].item() == 1


def test_fragments_are_per_chunk_and_missing_fragments_are_ignored():
    # the same fragment number in two chunks is two fragments; rows without fragment are not checked
    rows = [(f, 0, 1 if f < CHUNKSIZE else 2, 1, 1.0) for f in range(0, 2 * CHUNKSIZE)]
    rows += [(f, 1, 3 + f % 2, 2, np.nan) for f in range(0, 2 * CHUNKSIZE)]
    identity, roi0 = tables(rows)
    assert checks.fragment_identity_conflicts(identity, roi0, CHUNKSIZE).empty


def test_missing_fly_stretches():
    rows = [r for r in two_flies(range(0, 100))
            if not (10 <= r[0] <= 14 and r[3] == 2)   # fly 2 missing in 10-14
            and not (50 <= r[0] <= 51)]               # no row at all in 50-51
    identity, _ = tables(rows)
    out = checks.missing_fly_stretches(identity, 2)
    assert out[["first_frame", "last_frame", "frames", "min_flies", "missing"]].values.tolist() == [
        [10, 14, 5, 1, "2"],
        [50, 51, 2, 0, "1 2"],
    ]
    # frames outside the table, in the range asked, count as missing too
    out = checks.missing_fly_stretches(identity, 2, first_frame=0, last_frame=104)
    assert out.iloc[-1][["first_frame", "last_frame", "min_flies"]].tolist() == [100, 104, 0]


def test_no_missing_flies():
    identity, _ = tables(two_flies(range(0, 100)))
    assert checks.missing_fly_stretches(identity, 2).empty


def test_raise_if_conflicts():
    rows = [(f, 0, 1 + (f == 5), 1, 1.0) for f in range(10)]
    identity, roi0 = tables(rows)
    result = checks.run_checks(identity, roi0, 1, CHUNKSIZE)
    assert not result["ok"]
    assert "chunk 0 fragment 1" in result["summary"] and "in frames 5" in result["summary"]
    with pytest.raises(checks.FragmentIdentityError):
        checks.raise_if_conflicts(result)
    checks.raise_if_conflicts(result, allow=True)


# --- on the synthetic experiment -------------------------------------------------------------------


def md5(path):
    with open(path, "rb") as handle:
        return hashlib.md5(handle.read()).hexdigest()


def write_val_feathers(basedir, conflict=False, drop_fly=None):
    """IDENTITY_VAL / ROI_0_VAL / CONCATENATION_VAL feathers as integrate-human-annotations writes them,
    from the machine tables of the synthetic dbfile"""
    folder = os.path.join(basedir, "flyhostel", "validation")
    with sqlite3.connect(synthetic.dbfile_path(basedir)) as conn:
        identity = pd.read_sql("SELECT frame_number, in_frame_index, local_identity, identity FROM IDENTITY", conn)
        roi0 = pd.read_sql("SELECT frame_number, in_frame_index, x, y, fragment, modified, class_name FROM ROI_0", conn)
        concatenation = pd.read_sql("SELECT chunk, identity, local_identity FROM CONCATENATION", conn)
    identity["validated"] = 0.0
    roi0["validated"] = 0.0
    roi0["chunk"] = roi0["frame_number"] // synthetic.CHUNKSIZE
    roi0["frame_idx"] = roi0["frame_number"] % synthetic.CHUNKSIZE
    if conflict:
        # frame 10: the blob of local identity 2 is given the fragment of local identity 1
        frag1 = roi0.merge(identity.loc[(identity["frame_number"] == 10) & (identity["local_identity"] == 1)],
                           on=["frame_number", "in_frame_index"])["fragment"].item()
        other = identity.loc[(identity["frame_number"] == 10) & (identity["local_identity"] == 2), "in_frame_index"].item()
        roi0.loc[(roi0["frame_number"] == 10) & (roi0["in_frame_index"] == other), "fragment"] = frag1
    if drop_fly is not None:
        frames, fly = drop_fly
        drop = identity["frame_number"].isin(frames) & (identity["identity"] == fly)
        keys = identity.loc[drop, ["frame_number", "in_frame_index"]]
        identity = identity.loc[~drop]
        roi0 = roi0.merge(keys, how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")
    for name, df in [("IDENTITY_VAL", identity), ("ROI_0_VAL", roi0), ("CONCATENATION_VAL", concatenation)]:
        df.reset_index(drop=True).to_feather(os.path.join(folder, f"{name}.feather"))
    return folder


def val_rows(dbfile):
    with sqlite3.connect(dbfile) as conn:
        return conn.execute("SELECT COUNT(*) FROM IDENTITY_VAL").fetchone()[0]


def test_save_refuses_fragment_conflicts(experiment_copy):
    from flyhostel.data.human_validation.cvat.main import save_human_annotations
    folder = write_val_feathers(experiment_copy, conflict=True)
    dbfile = synthetic.dbfile_path(experiment_copy)
    before = md5(dbfile)

    with pytest.raises(checks.FragmentIdentityError):
        save_human_annotations(synthetic.EXPERIMENT, folder, frames_from_annotation=True)
    assert md5(dbfile) == before
    summary = json.load(open(os.path.join(folder, checks.CHECKS_FILES["json"])))
    assert not summary["ok"] and summary["n_fragment_conflicts"] == 1
    assert "in frames 10" in open(os.path.join(folder, checks.CHECKS_FILES["summary"])).read()

    # overridden: written, and the summary still says what is wrong
    save_human_annotations(synthetic.EXPERIMENT, folder, frames_from_annotation=True,
                           allow_fragment_identity_conflicts=True)
    assert val_rows(dbfile) == len(pd.read_feather(os.path.join(folder, "IDENTITY_VAL.feather")))


def test_save_warns_missing_flies_with_zt(experiment_copy):
    from flyhostel.data.human_validation.cvat.main import save_human_annotations
    folder = write_val_feathers(experiment_copy, drop_fly=(range(30, 40), 2))
    save_human_annotations(synthetic.EXPERIMENT, folder, frames_from_annotation=True)

    assert val_rows(synthetic.dbfile_path(experiment_copy)) == synthetic.N_FRAMES * 2 - 10
    missing = pd.read_csv(os.path.join(folder, checks.CHECKS_FILES["missing"]))
    assert missing[["first_frame", "last_frame", "frames", "min_flies"]].values.tolist() == [[30, 39, 10, 1]]
    assert str(missing["missing"].item()) == "2"
    zt = (synthetic.T_AFTER_REF + synthetic.frame_time(30) / 1000) / 3600
    assert missing["zt_start"].item() == pytest.approx(zt, abs=1e-3)
    text = open(os.path.join(folder, checks.CHECKS_FILES["summary"])).read()
    assert "[OK] One identity per fragment" in text and "[WARNING] Every fly in every frame" in text


def test_check_command_is_read_only(experiment_copy, tmp_path):
    from flyhostel.data.bin.human_validation.check import main
    folder = write_val_feathers(experiment_copy, conflict=True)
    dbfile = synthetic.dbfile_path(experiment_copy)
    before = {name: md5(os.path.join(folder, name)) for name in os.listdir(folder)}
    db_before = md5(dbfile)

    # feathers have a conflict, the dbfile's _VAL tables (copies of the machine tables) do not
    with pytest.raises(SystemExit) as exit_info:
        main(["--experiment", synthetic.EXPERIMENT])
    assert exit_info.value.code == 1
    with pytest.raises(SystemExit) as exit_info:
        main(["--experiment", synthetic.EXPERIMENT, "--tables", "db", "--output", str(tmp_path / "out")])
    assert exit_info.value.code == 0
    assert os.path.exists(tmp_path / "out" / "db" / checks.CHECKS_FILES["json"])

    assert md5(dbfile) == db_before
    assert {name: md5(os.path.join(folder, name)) for name in os.listdir(folder)} == before
