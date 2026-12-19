"""
Checks run on the validated tables (IDENTITY_VAL, ROI_0_VAL) of every human-annotation integration:
integrate-human-annotations, save-human-annotations (and so the idtrackerai-validator's Integrate / Save),
and check-human-annotations, which runs them read-only on the tables of any experiment.

1. One identity per fragment (hard): an idtrackerai fragment (chunk, fragment) is one fly, so all its rows
   must carry the same local identity. save-human-annotations refuses to write the tables when a fragment
   carries more than one, unless it is given --allow-fragment-identity-conflicts.
2. Every fly in every frame (warning): from the first to the last frame of the table, the frames where
   fewer than number_of_animals flies have a row, grouped into stretches of consecutive frames, with their ZT.

The summary is printed and saved in the folder of the tables (CHECKS_FILES), overwritten on every run.

integrate-human-annotations also keeps its result in CACHE_DIR next to the tables (remember), with the size and
mtime of the feathers it wrote and of the dbfile: save-human-annotations, which checks the same feathers again
right after, reuses it (recall) instead of running the checks again (~35 s on an 18X night) when nothing differs,
and runs them otherwise (a file changed or missing, other frames, an old or unreadable record).
"""
import json
import logging
import os.path
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from flyhostel.data.human_validation.cvat.gap_fill import INTERPOLATED

logger = logging.getLogger(__name__)

# files written next to the tables (in the validation folder) by write_checks
CHECKS_FILES = {
    "summary": "integration_checks.txt",
    "json": "integration_checks.json",
    "conflicts": "fragment_identity_conflicts.csv",
    "missing": "missing_flies.csv",
}
# integrate-human-annotations' result, reused by save-human-annotations (remember / recall)
CACHE_DIR = "integration_checks_cache"
# bump when run_checks gives other results for the same tables
CACHE_VERSION = 1
# the tables the integration writes (the record holds their size and mtime)
TABLE_NAMES = ("IDENTITY_VAL", "ROI_0_VAL", "CONCATENATION_VAL")
# stretches / fragments listed in the printed summary (all of them are in the csv files)
MAX_LISTED = 20
# frames of a conflicting identity listed one by one up to this many, as a range after
MAX_FRAMES_LISTED = 10


class FragmentIdentityError(ValueError):
    """A fragment carries more than one local identity"""


def _fly_column(identity):
    """identity (the experiment's identity, 1..N) when present, else local_identity"""
    return "identity" if "identity" in identity.columns else "local_identity"


def fragment_identity_conflicts(identity, roi0, chunksize):
    """
    Fragments with more than one local identity.

    identity: IDENTITY_VAL rows (frame_number, in_frame_index, local_identity[, identity])
    roi0: ROI_0_VAL rows (frame_number, in_frame_index, fragment)
    Rows without fragment (crossings, boxes drawn by the human) are not checked.

    Returns one row per (chunk, fragment, local_identity) of the fragments in conflict:
    chunk, fragment, local_identity, majority (True for the identity with most rows of the fragment),
    rows, first_frame, last_frame, frames (frame numbers, ' '-separated, of the rows of that identity; empty for the majority)
    """
    columns = ["chunk", "fragment", "local_identity", "majority", "rows", "first_frame", "last_frame", "frames"]
    data = identity[["frame_number", "in_frame_index", "local_identity"]].merge(
        roi0[["frame_number", "in_frame_index", "fragment"]],
        on=["frame_number", "in_frame_index"], how="inner",
    )
    data = data.loc[~data["fragment"].isna() & ~data["local_identity"].isna()]
    data = data.assign(chunk=data["frame_number"] // chunksize)

    n_lids = data.groupby(["chunk", "fragment"])["local_identity"].nunique()
    bad = n_lids[n_lids > 1].reset_index()[["chunk", "fragment"]]
    if bad.empty:
        return pd.DataFrame(columns=columns)

    data = data.merge(bad, on=["chunk", "fragment"])
    out = data.groupby(["chunk", "fragment", "local_identity"]).agg(
        rows=("frame_number", "size"),
        first_frame=("frame_number", "min"),
        last_frame=("frame_number", "max"),
        frames=("frame_number", lambda x: " ".join(str(v) for v in np.sort(x.values))),
    ).reset_index()
    out["majority"] = out.groupby(["chunk", "fragment"])["rows"].rank(method="first", ascending=False) == 1
    # the frames that disagree with the fragment are those of the other identities
    out.loc[out["majority"], "frames"] = ""
    out["chunk"] = out["chunk"].astype(int)
    out["local_identity"] = out["local_identity"].astype(int)
    return out.sort_values(["chunk", "fragment", "rows"], ascending=[True, True, False])[columns].reset_index(drop=True)


def missing_fly_stretches(identity, number_of_animals, first_frame=None, last_frame=None):
    """
    Stretches of consecutive frames where fewer than number_of_animals flies have a row.

    A fly is a distinct identity (identity column, else local_identity) other than 0;
    with a single animal, any row. Frames with no row at all count as 0 flies.
    first_frame, last_frame (included): range checked. Default: first and last frame of the table.

    Returns first_frame, last_frame, frames, min_flies (fewest flies in a frame of the stretch),
    missing (identities without a row in at least one frame of the stretch, ' '-separated)
    """
    columns = ["first_frame", "last_frame", "frames", "min_flies", "missing"]
    if identity.empty:
        return pd.DataFrame(columns=columns)
    if first_frame is None:
        first_frame = int(identity["frame_number"].min())
    if last_frame is None:
        last_frame = int(identity["frame_number"].max())
    first_frame, last_frame = int(first_frame), int(last_frame)
    n_frames = last_frame - first_frame + 1
    if n_frames <= 0:
        return pd.DataFrame(columns=columns)

    data = identity.loc[(identity["frame_number"] >= first_frame) & (identity["frame_number"] <= last_frame)]
    fly = _fly_column(data)
    if number_of_animals > 1:
        data = data.loc[~data[fly].isna() & (data[fly] != 0)]
        data = data.drop_duplicates(["frame_number", fly])
    offsets = (data["frame_number"].values - first_frame).astype(np.int64)
    counts = np.bincount(offsets, minlength=n_frames)

    short = counts < number_of_animals
    if not short.any():
        return pd.DataFrame(columns=columns)

    # runs of consecutive short frames
    edges = np.diff(np.concatenate([[0], short.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1   # included

    # which flies are missing in each stretch: a fly is present in every frame of the stretch
    # when its cumulative count of present frames grows by the stretch length
    flies = sorted(int(v) for v in data[fly].dropna().unique()) if number_of_animals > 1 else []
    expected = list(range(1, number_of_animals + 1)) if fly == "identity" else flies
    expected = sorted(set(expected) | set(flies))
    missing = [[] for _ in starts]
    for value in expected:
        present = np.zeros(n_frames, dtype=np.int64)
        present[offsets[data[fly].values == value]] = 1
        cumulative = np.concatenate([[0], np.cumsum(present)])
        complete = (cumulative[ends + 1] - cumulative[starts]) == (ends - starts + 1)
        for i in np.flatnonzero(~complete):
            missing[i].append(str(value))

    # minimum over [start, end]: reduceat over the segments start..end+1, every other one
    bounds = np.stack([starts, ends + 1], axis=1).ravel()
    padded = np.concatenate([counts, [0]])
    min_flies = np.minimum.reduceat(padded, bounds)[::2]
    return pd.DataFrame({
        "first_frame": starts + first_frame,
        "last_frame": ends + first_frame,
        "frames": ends - starts + 1,
        "min_flies": min_flies,
        "missing": [" ".join(m) for m in missing],
    })[columns]


def _connect_ro(dbfile):
    """Read-only connection, closed at the end of the with block"""
    return closing(sqlite3.connect(f"file:{os.path.abspath(dbfile)}?mode=ro", uri=True))


def read_chunksize(dbfile):
    with _connect_ro(dbfile) as conn:
        return int(float(conn.execute("SELECT value FROM METADATA WHERE field = 'chunksize'").fetchone()[0]))


def zt_of_frames(dbfile, frame_numbers, t_after_ref):
    """ZT (hours) of each frame: (frame_time in STORE_INDEX + t_after_ref) / 3600. NaN for frames not in STORE_INDEX"""
    frame_numbers = [int(f) for f in frame_numbers]
    times = {}
    with _connect_ro(dbfile) as conn:
        for i in range(0, len(frame_numbers), 500):
            batch = sorted(set(frame_numbers[i:i + 500]))
            placeholders = ",".join("?" * len(batch))
            rows = conn.execute(
                f"SELECT frame_number, frame_time FROM STORE_INDEX WHERE frame_number IN ({placeholders})", batch
            ).fetchall()
            times.update(dict(rows))
    return [round((times[f] / 1000 + t_after_ref) / 3600, 3) if f in times else np.nan for f in frame_numbers]


def _t_after_ref(dbfile, number_of_animals):
    """Seconds from ZT0 to frame_time 0 (load_meta_info), or None when the metadata does not tell"""
    from flyhostel.utils.utils import load_meta_info
    try:
        return load_meta_info(dbfile, 0 if number_of_animals == 1 else 1)["t_after_ref"]
    except Exception as error:     # no reference_hour in the metadata: no ZT
        logger.warning("Cannot compute ZT of %s: %s", dbfile, error)
        return None


def _frames_text(frames):
    frames = frames.split()
    if len(frames) <= MAX_FRAMES_LISTED:
        return ", ".join(frames)
    return f"{frames[0]}-{frames[-1]} ({len(frames)} frames)"


def run_checks(identity, roi0, number_of_animals, chunksize, dbfile=None, first_frame=None, last_frame=None, label=""):
    """
    Run both checks on validated tables. Returns a dict:
        ok (bool, fragment check passed), label, number_of_animals, first_frame, last_frame,
        conflicts (DataFrame, see fragment_identity_conflicts), missing (DataFrame, see missing_fly_stretches,
        with zt_start and zt_end when dbfile is given), summary (str, what is printed)
    dbfile: the experiment's dbfile, only read (STORE_INDEX and METADATA) to give the ZT of the stretches
    """
    if first_frame is None and not identity.empty:
        first_frame = int(identity["frame_number"].min())
    if last_frame is None and not identity.empty:
        last_frame = int(identity["frame_number"].max())

    conflicts = fragment_identity_conflicts(identity, roi0, chunksize)
    missing = missing_fly_stretches(identity, number_of_animals, first_frame, last_frame)
    missing["chunk"] = missing["first_frame"] // chunksize
    missing["zt_start"] = np.nan
    missing["zt_end"] = np.nan
    if dbfile is not None and not missing.empty:
        t_after_ref = _t_after_ref(dbfile, number_of_animals)
        if t_after_ref is not None:
            missing["zt_start"] = zt_of_frames(dbfile, missing["first_frame"], t_after_ref)
            missing["zt_end"] = zt_of_frames(dbfile, missing["last_frame"], t_after_ref)
    missing = missing[["first_frame", "last_frame", "frames", "chunk", "zt_start", "zt_end", "min_flies", "missing"]]

    result = {
        "ok": conflicts.empty, "label": label, "number_of_animals": int(number_of_animals),
        "first_frame": first_frame, "last_frame": last_frame,
        "conflicts": conflicts, "missing": missing,
        # rows put on 1-3 frame gaps by gap_fill (validated == 3): counted, not problems
        "interpolated": int((identity["validated"] == INTERPOLATED).sum()) if "validated" in identity.columns else 0,
    }
    result["summary"] = format_summary(result)
    return result


def format_summary(result):
    conflicts, missing = result["conflicts"], result["missing"]
    lines = [f"=== Integration checks{' (' + result['label'] + ')' if result['label'] else ''}: "
             f"frames {result['first_frame']}-{result['last_frame']}, {result['number_of_animals']} flies ==="]

    fragments = conflicts[["chunk", "fragment"]].drop_duplicates()
    if fragments.empty:
        lines.append("[OK] One identity per fragment: no fragment carries more than one local identity")
    else:
        lines.append(f"[ERROR] One identity per fragment: {len(fragments)} fragment(s) carry more than one local identity")
        for k, ((chunk, fragment), group) in enumerate(conflicts.groupby(["chunk", "fragment"], sort=False)):
            if k == MAX_LISTED:
                lines.append(f"  ... and {len(fragments) - MAX_LISTED} more (see {CHECKS_FILES['conflicts']})")
                break
            parts = []
            for _, row in group.iterrows():
                if row["majority"]:
                    parts.append(f"local_identity {row['local_identity']} in {row['rows']} frames ({row['first_frame']}-{row['last_frame']})")
                else:
                    parts.append(f"local_identity {row['local_identity']} in frames {_frames_text(row['frames'])}")
            lines.append(f"  chunk {chunk} fragment {int(fragment)}: " + "; ".join(parts))

    if missing.empty:
        lines.append(f"[OK] Every fly in every frame: all {result['number_of_animals']} flies have a row in every frame")
    else:
        lines.append(f"[WARNING] Every fly in every frame: {int(missing['frames'].sum())} frame(s) with fewer than "
                     f"{result['number_of_animals']} flies, in {len(missing)} stretch(es)")
        listed = missing.sort_values("frames", ascending=False).head(MAX_LISTED).sort_values("first_frame")
        for _, row in listed.iterrows():
            zt = "" if np.isnan(row["zt_start"]) else f" ZT {row['zt_start']:.3f}-{row['zt_end']:.3f}"
            lines.append(f"  frames {row['first_frame']}-{row['last_frame']} ({row['frames']} frames, chunk {row['chunk']}{zt}): "
                         f"as few as {row['min_flies']} flies, missing {row['missing'] or '?'}")
        if len(missing) > MAX_LISTED:
            lines.append(f"  ... {len(missing) - MAX_LISTED} shorter stretch(es) not listed (see {CHECKS_FILES['missing']})")
    if result.get("interpolated"):
        lines.append(f"[INFO] Short gaps filled: {result['interpolated']} fly-frame(s) of 1-3 frame gaps interpolated "
                     "(validated=3, interpolated_gaps.csv)")
    return "\n".join(lines)


def write_checks(result, folder):
    """Save the summary, a json for programs (e.g. the validator) and the full lists next to the tables"""
    paths = {key: os.path.join(folder, name) for key, name in CHECKS_FILES.items()}
    with open(paths["summary"], "w") as handle:
        handle.write(result["summary"] + "\n")
    result["conflicts"].to_csv(paths["conflicts"], index=False)
    result["missing"].to_csv(paths["missing"], index=False)
    fragments = result["conflicts"][["chunk", "fragment"]].drop_duplicates()
    summary = {
        "label": result["label"],
        "ok": bool(result["ok"]),
        "first_frame": result["first_frame"], "last_frame": result["last_frame"],
        "number_of_animals": result["number_of_animals"],
        "fragment_conflicts": [
            {"chunk": int(row["chunk"]), "fragment": int(row["fragment"]),
             "identities": [
                 {"local_identity": int(r["local_identity"]), "rows": int(r["rows"]), "majority": bool(r["majority"]),
                  "first_frame": int(r["first_frame"]), "last_frame": int(r["last_frame"])}
                 for _, r in result["conflicts"].loc[
                     (result["conflicts"]["chunk"] == row["chunk"]) & (result["conflicts"]["fragment"] == row["fragment"])
                 ].iterrows()
             ]}
            for _, row in fragments.head(1000).iterrows()
        ],
        "n_fragment_conflicts": len(fragments),
        "missing_frames": int(result["missing"]["frames"].sum()),
        "missing_stretches": [
            {k: (None if isinstance(v, float) and np.isnan(v) else (v.item() if hasattr(v, "item") else v))
             for k, v in row.items()}
            for row in result["missing"].head(1000).to_dict("records")
        ],
        "n_missing_stretches": len(result["missing"]),
        **({"interpolated_rows": result["interpolated"]} if result.get("interpolated") else {}),
        "files": {key: os.path.basename(path) for key, path in paths.items()},
    }
    with open(paths["json"], "w") as handle:
        json.dump(summary, handle, indent=1)
    return paths


def report(result, folder=None):
    """Print the summary and save it in folder when given"""
    print(result["summary"])
    if folder is not None:
        paths = write_checks(result, folder)
        print(f"Integration checks saved to {paths['summary']}")
    return result


def raise_if_conflicts(result, allow=False):
    """Raise FragmentIdentityError when a fragment carries more than one local identity, unless allow"""
    if result["ok"]:
        return
    n = len(result["conflicts"][["chunk", "fragment"]].drop_duplicates())
    if allow:
        logger.warning("%s fragment(s) carry more than one local identity: going on because the check was overridden", n)
        return
    raise FragmentIdentityError(
        f"{n} fragment(s) carry more than one local identity (listed above). Fix the annotations and integrate again, "
        "or pass --allow-fragment-identity-conflicts to write the tables anyway"
    )


def read_feather_tables(folder):
    """IDENTITY_VAL and ROI_0_VAL feathers of an integration (the folder of integrate-human-annotations)"""
    identity = pd.read_feather(os.path.join(folder, "IDENTITY_VAL.feather"))
    roi0 = pd.read_feather(os.path.join(folder, "ROI_0_VAL.feather"))
    return identity, roi0


def read_db_tables(dbfile, first_frame=None, last_frame=None):
    """IDENTITY_VAL and ROI_0_VAL tables of a dbfile, opened read-only. None when the dbfile has none"""
    where, params = "", []
    if first_frame is not None and last_frame is not None:
        where, params = " WHERE frame_number >= ? AND frame_number <= ?", [int(first_frame), int(last_frame)]
    with _connect_ro(dbfile) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"IDENTITY_VAL", "ROI_0_VAL"} <= tables:
            return None
        id_columns = {row[1] for row in conn.execute("PRAGMA table_info(IDENTITY_VAL)")}
        columns = "frame_number, in_frame_index, local_identity" + (", identity" if "identity" in id_columns else "")
        identity = pd.read_sql(f"SELECT {columns} FROM IDENTITY_VAL{where}", conn, params=params)
        roi0 = pd.read_sql(f"SELECT frame_number, in_frame_index, fragment FROM ROI_0_VAL{where}", conn, params=params)
    return identity, roi0


# --- integrate's result reused by save-human-annotations ------------------------------------------------


def _file_stamp(path):
    stat = os.stat(path)
    return [int(stat.st_size), int(stat.st_mtime_ns)]


def source_stamp(folder, dbfile=None):
    """[size, mtime_ns] of the feathers of TABLE_NAMES in folder and of the dbfile (read for the ZT).
    None when a file is missing"""
    paths = {name: os.path.join(folder, f"{name}.feather") for name in TABLE_NAMES}
    if dbfile is not None:
        paths["dbfile"] = dbfile
    try:
        return {name: _file_stamp(path) for name, path in paths.items()}
    except OSError:
        return None


def _table_key(df, columns):
    """What run_checks reads of a table: rows, first / last frame and the dtypes of its columns"""
    frames = df["frame_number"]
    return {
        "rows": int(len(df)),
        "first": None if df.empty else int(frames.min()),
        "last": None if df.empty else int(frames.max()),
        "dtypes": {column: str(df[column].dtype) for column in columns if column in df.columns},
    }


def checks_key(identity, roi0, number_of_animals, chunksize):
    """Everything besides the files that decides run_checks' result. With the same feathers (source_stamp),
    the rows checked are those of [first, last] of each table, so rows + first + last say which they are"""
    return {
        "version": CACHE_VERSION,
        "number_of_animals": int(number_of_animals),
        "chunksize": int(chunksize),
        "identity": _table_key(identity, ["frame_number", "in_frame_index", "local_identity", "identity"]),
        "roi0": _table_key(roi0, ["frame_number", "in_frame_index", "fragment"]),
    }


def _cache_paths(folder):
    cache = os.path.join(folder, CACHE_DIR)
    return cache, {name: os.path.join(cache, name) for name in ("record.json", "conflicts.feather", "missing.feather")}


def forget(folder):
    """Remove the record: nothing will be reused until remember writes one again"""
    _, paths = _cache_paths(folder)
    try:
        os.remove(paths["record.json"])
    except FileNotFoundError:
        pass


def remember(result, folder, stamp, key):
    """Keep result (of run_checks on the tables whose files have stamp, key: checks_key) for recall.
    The record is written last (temporary file + os.replace): a record that is there is complete"""
    forget(folder)
    if stamp is None:
        return False
    cache, paths = _cache_paths(folder)
    try:
        os.makedirs(cache, exist_ok=True)
        result["conflicts"].reset_index(drop=True).to_feather(paths["conflicts.feather"])
        result["missing"].reset_index(drop=True).to_feather(paths["missing.feather"])
        record = {
            "stamp": stamp, "key": key,
            "first_frame": result["first_frame"], "last_frame": result["last_frame"],
            "outputs": {name: _file_stamp(paths[name]) for name in ("conflicts.feather", "missing.feather")},
            **({"interpolated": int(result["interpolated"])} if result.get("interpolated") else {}),
        }
        temporary = paths["record.json"] + ".tmp"
        with open(temporary, "w") as handle:
            json.dump(record, handle, indent=1)
        os.replace(temporary, paths["record.json"])
        return True
    except Exception as error:      # never fail an integration for its cache
        logger.warning("Could not keep the integration checks for save-human-annotations: %s", error)
        forget(folder)
        return False


def recall(folder, stamp, key, label=""):
    """run_checks' result kept by remember, when it was made from the same files (stamp) and tables (key);
    with this label. None otherwise (also when anything of the record cannot be read)"""
    if stamp is None:
        return None
    _, paths = _cache_paths(folder)
    try:
        with open(paths["record.json"]) as handle:
            record = json.load(handle)
        if record.get("stamp") != stamp or record.get("key") != key:
            return None
        if any(_file_stamp(paths[name]) != value for name, value in record["outputs"].items()):
            return None
        conflicts = pd.read_feather(paths["conflicts.feather"])
        missing = pd.read_feather(paths["missing.feather"])
    except Exception as error:
        if not isinstance(error, FileNotFoundError):
            logger.warning("Integration checks kept by the integration not readable, running them again: %s", error)
        return None
    result = {
        "ok": conflicts.empty, "label": label, "number_of_animals": key["number_of_animals"],
        "first_frame": record["first_frame"], "last_frame": record["last_frame"],
        "conflicts": conflicts, "missing": missing, "interpolated": int(record.get("interpolated", 0)),
    }
    result["summary"] = format_summary(result)
    return result
