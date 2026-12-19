"""
save-human-annotations reuses the integration checks integrate-human-annotations just made from the same feathers
(integration_checks.remember / recall) instead of running them again, and gives the same files as a full run.
"""
import os

import numpy as np
import pandas as pd
import pytest

from flyhostel.data.human_validation.cvat import integration_checks as checks
from flyhostel.tests import synthetic_experiment as synthetic
from flyhostel.tests.test_integration_checks import write_val_feathers, val_rows, tables, two_flies, CHUNKSIZE

OUTPUTS = [checks.CHECKS_FILES[k] for k in ("summary", "json", "conflicts", "missing")]


def as_integrate(basedir, folder):
    """What integrate-human-annotations does after writing the feathers: run the checks and keep them"""
    from flyhostel.utils import get_dbfile, get_number_of_animals, get_chunksize
    dbfile = get_dbfile(basedir)
    identity, roi0 = checks.read_feather_tables(folder)
    stamp = checks.source_stamp(folder, dbfile)
    n, chunksize = get_number_of_animals(synthetic.EXPERIMENT), get_chunksize(synthetic.EXPERIMENT)
    result = checks.run_checks(identity, roi0, n, chunksize, dbfile=dbfile, label="integrate-human-annotations")
    checks.report(result, folder)
    assert checks.remember(result, folder, stamp, checks.checks_key(identity, roi0, n, chunksize))
    return result


def outputs(folder):
    return {name: open(os.path.join(folder, name), "rb").read() for name in OUTPUTS}


@pytest.fixture
def counting(monkeypatch):
    """Counts run_checks calls"""
    calls = []
    original = checks.run_checks

    def run_checks(*args, **kwargs):
        calls.append(kwargs.get("label"))
        return original(*args, **kwargs)
    monkeypatch.setattr(checks, "run_checks", run_checks)
    return calls


def save(folder, **kwargs):
    from flyhostel.data.human_validation.cvat.main import save_human_annotations
    save_human_annotations(synthetic.EXPERIMENT, folder, frames_from_annotation=True, **kwargs)


@pytest.mark.parametrize("variant", [{}, {"drop_fly": (range(30, 40), 2)}, {"conflict": True}])
def test_save_reuses_the_integration_checks(experiment_copy, counting, variant):
    folder = write_val_feathers(experiment_copy, **variant)
    dbfile = synthetic.dbfile_path(experiment_copy)
    as_integrate(experiment_copy, folder)
    counting.clear()

    # the files a full run of save's checks gives, the dbfile untouched
    from flyhostel.utils import get_number_of_animals, get_chunksize
    identity, roi0 = checks.read_feather_tables(folder)
    expected = checks.run_checks(identity, roi0, get_number_of_animals(synthetic.EXPERIMENT),
                                 get_chunksize(synthetic.EXPERIMENT), dbfile=dbfile, label="save-human-annotations")
    recalled = checks.recall(folder, checks.source_stamp(folder, dbfile),
                             checks.checks_key(identity, roi0, get_number_of_animals(synthetic.EXPERIMENT),
                                               get_chunksize(synthetic.EXPERIMENT)),
                             label="save-human-annotations")
    assert recalled is not None
    for name in ("conflicts", "missing"):
        pd.testing.assert_frame_equal(recalled[name], expected[name].reset_index(drop=True), check_dtype=True)
    for name in ("ok", "label", "number_of_animals", "first_frame", "last_frame", "summary"):
        assert recalled[name] == expected[name]
    counting.clear()

    os.makedirs(os.path.join(experiment_copy, "full"), exist_ok=True)
    reference = os.path.join(experiment_copy, "full")
    checks.write_checks(expected, reference)

    if variant.get("conflict"):
        with pytest.raises(checks.FragmentIdentityError):
            save(folder)
    else:
        save(folder)
        assert val_rows(dbfile) == len(identity)
    assert counting == []      # not run again
    assert outputs(folder) == outputs(reference)


def test_save_runs_the_checks_when_a_feather_changed(experiment_copy, counting):
    folder = write_val_feathers(experiment_copy)
    as_integrate(experiment_copy, folder)
    # integrated again by hand / another program: fly 2 missing in 30-39 now
    write_val_feathers(experiment_copy, drop_fly=(range(30, 40), 2))
    counting.clear()
    save(folder)
    assert counting == ["save-human-annotations"]
    missing = pd.read_csv(os.path.join(folder, checks.CHECKS_FILES["missing"]))
    assert missing[["first_frame", "last_frame"]].values.tolist() == [[30, 39]]


def test_save_runs_the_checks_when_only_the_mtime_changed(experiment_copy, counting):
    folder = write_val_feathers(experiment_copy)
    as_integrate(experiment_copy, folder)
    path = os.path.join(folder, "ROI_0_VAL.feather")
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    counting.clear()
    save(folder)
    assert counting == ["save-human-annotations"]


def test_save_runs_the_checks_without_record(experiment_copy, counting):
    folder = write_val_feathers(experiment_copy)
    as_integrate(experiment_copy, folder)
    os.remove(os.path.join(folder, checks.CACHE_DIR, "record.json"))
    counting.clear()
    save(folder)
    assert counting == ["save-human-annotations"]


@pytest.mark.parametrize("damage", ["record", "version", "conflicts", "feather_missing"])
def test_unreadable_or_old_record_is_not_used(experiment_copy, counting, damage):
    import json
    folder = write_val_feathers(experiment_copy)
    as_integrate(experiment_copy, folder)
    cache = os.path.join(folder, checks.CACHE_DIR)
    if damage == "record":
        open(os.path.join(cache, "record.json"), "w").write("{not json")
    elif damage == "version":
        record = json.load(open(os.path.join(cache, "record.json")))
        record["key"]["version"] = checks.CACHE_VERSION - 1
        json.dump(record, open(os.path.join(cache, "record.json"), "w"))
    elif damage == "conflicts":
        open(os.path.join(cache, "conflicts.feather"), "wb").write(b"garbage")
    else:
        os.remove(os.path.join(folder, "CONCATENATION_VAL.feather"))
    counting.clear()
    if damage == "feather_missing":
        with pytest.raises(FileNotFoundError):
            save(folder)
    else:
        save(folder)
    assert counting == ([] if damage == "feather_missing" else ["save-human-annotations"])


def test_other_frames_or_dbfile_are_a_miss(tmp_path):
    folder = str(tmp_path)
    identity, roi0 = tables(two_flies(range(0, 200)))
    for name, df in [("IDENTITY_VAL", identity), ("ROI_0_VAL", roi0), ("CONCATENATION_VAL", identity.head(1))]:
        df.to_feather(os.path.join(folder, f"{name}.feather"))
    dbfile = os.path.join(folder, "db.db")
    open(dbfile, "w").write("x")
    result = checks.run_checks(identity, roi0, 2, CHUNKSIZE)
    stamp = checks.source_stamp(folder, dbfile)
    key = checks.checks_key(identity, roi0, 2, CHUNKSIZE)
    assert checks.remember(result, folder, stamp, key)
    assert checks.recall(folder, stamp, key) is not None
    # the save's range drops frames
    part = identity.loc[identity["frame_number"] < 100]
    assert checks.recall(folder, stamp, checks.checks_key(part, roi0, 2, CHUNKSIZE)) is None
    # other number of animals / chunksize
    assert checks.recall(folder, stamp, checks.checks_key(identity, roi0, 3, CHUNKSIZE)) is None
    assert checks.recall(folder, stamp, checks.checks_key(identity, roi0, 2, CHUNKSIZE + 1)) is None
    # other dtype of a column the checks read
    assert checks.recall(folder, stamp, checks.checks_key(identity.astype({"identity": float}), roi0, 2, CHUNKSIZE)) is None
    # the dbfile changed
    open(dbfile, "w").write("xy")
    assert checks.recall(folder, checks.source_stamp(folder, dbfile), key) is None
    # a missing file: no stamp, nothing kept or recalled
    os.remove(dbfile)
    assert checks.source_stamp(folder, dbfile) is None
    assert checks.recall(folder, None, key) is None
    assert not checks.remember(result, folder, None, key)
    assert not os.path.exists(os.path.join(folder, checks.CACHE_DIR, "record.json"))


def test_round_trip_of_empty_and_full_results(tmp_path):
    folder = str(tmp_path)
    for rows in (two_flies(range(0, 50)),
                 [r for r in two_flies(range(0, 50)) if not (10 <= r[0] <= 14 and r[3] == 2)]
                 + [(f, 2, 1, 1, 1.0) for f in range(20, 23)]):
        identity, roi0 = tables(rows)
        for name, df in [("IDENTITY_VAL", identity), ("ROI_0_VAL", roi0), ("CONCATENATION_VAL", identity.head(1))]:
            df.to_feather(os.path.join(folder, f"{name}.feather"))
        result = checks.run_checks(identity, roi0, 2, CHUNKSIZE, label="x")
        stamp, key = checks.source_stamp(folder), checks.checks_key(identity, roi0, 2, CHUNKSIZE)
        checks.remember(result, folder, stamp, key)
        back = checks.recall(folder, stamp, key, label="x")
        for name in ("conflicts", "missing"):
            pd.testing.assert_frame_equal(back[name], result[name].reset_index(drop=True))
        assert back["summary"] == result["summary"] and back["ok"] == result["ok"]
