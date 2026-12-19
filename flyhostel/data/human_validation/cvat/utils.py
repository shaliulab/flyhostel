import logging
import os.path
import sqlite3
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from flyhostel.utils.utils import get_dbfile, get_chunksize

logger=logging.getLogger(__name__)

def assign_in_frame_indices_old(data, number_of_animals, experiment=None):
    """
    Populate in_frame_index column so that no nan values are left
    """
    if experiment is None:
        chunksize=None
    else:
        chunksize=get_chunksize(experiment)

    data.reset_index(drop=True, inplace=True)
    if "in_frame_index" not in data.columns:
        data["in_frame_index"]=np.nan
    fn_index=data.loc[data["in_frame_index"].isna(), "frame_number"].unique().tolist()
    rows_to_annotate=data.loc[(data["frame_number"].isin(fn_index))]
    data_ok=data.drop(index=rows_to_annotate.index)

    new_rows=[]
    for frame_number in tqdm(fn_index, desc="Assign in frame index"):
        one_frame_data=rows_to_annotate.loc[rows_to_annotate["frame_number"]==frame_number].copy()
        try:
            last_in_frame_index=np.nanmax(one_frame_data["in_frame_index"])
        except AttributeError as error:
            if one_frame_data.shape[0]!=number_of_animals:
                raise error
            else:
                last_in_frame_index=-1

        if np.isnan(last_in_frame_index):
            last_in_frame_index=-1
        for i, row in one_frame_data.iterrows():
            if np.isnan(row["in_frame_index"]):
                one_frame_data.loc[i, "in_frame_index"]=last_in_frame_index+1
                last_in_frame_index+=1
        new_rows.append(one_frame_data)
        
    data=pd.concat([data_ok] + new_rows, axis=0)

    sorting_columns=["frame_number"]
    if "local_identity" in data.columns:
        sorting_columns+=["local_identity"]

    data["in_frame_index"]=data["in_frame_index"].astype(int)
    data.sort_values(sorting_columns, inplace=True)
    data.reset_index(drop=True, inplace=True)
    return data

def assign_in_frame_indices(data, number_of_animals, experiment=None):
    """
    Populate in_frame_index column so that no nan values are left

    In the frames where an in_frame_index is missing or repeated, the rows of the frame get 0, 1, 2 ... in their order.
    Returns the data sorted by frame_number (and local_identity)
    """
    if experiment is None:
        chunksize=None
    else:
        chunksize=get_chunksize(experiment)

    data.reset_index(drop=True, inplace=True)
    if "in_frame_index" not in data.columns:
        data["in_frame_index"]=np.nan

    sorting_columns=["frame_number"]
    if "local_identity" in data.columns:
        sorting_columns+=["local_identity"]

    if len(sorting_columns)==1:
        # sort_values on one column is not stable: keep the order in which the rows reach it
        return _assign_in_frame_indices_loop(data, chunksize, sorting_columns)

    missing=data["in_frame_index"].isna().values
    # frames where an in_frame_index appears more than once (value_counts skips missing in_frame_index,
    # but those frames are selected anyway)
    duplicated=data.duplicated(["frame_number", "in_frame_index"], keep=False).values & ~missing
    flagged=data["frame_number"].isin(data["frame_number"].values[missing | duplicated]).values

    if flagged.any():
        rows_to_annotate=data.loc[flagged].copy()
        rows_to_annotate["in_frame_index"]=rows_to_annotate.groupby("frame_number", sort=False).cumcount().values.astype(np.int64)
        # the rows of each frame stay together and in their order: the multi-column sort below is stable,
        # so the frames can come in any order (before, one frame at a time in the order of a set)
        data=pd.concat([data.loc[~flagged], rows_to_annotate], axis=0)
    else:
        data=pd.concat([data], axis=0)

    data.sort_values(sorting_columns, inplace=True)
    data.reset_index(drop=True, inplace=True)
    _raise_if_repeated_in_frame_index(data, chunksize)
    return data


def _raise_if_repeated_in_frame_index(data, chunksize):
    if not data.duplicated(["frame_number", "in_frame_index"]).any():
        return
    counts=data.groupby(["frame_number", "in_frame_index"]).size().reset_index(name="count")
    mistakes=counts.loc[counts["count"]>1].groupby("frame_number").first().reset_index()
    if mistakes.shape[0]>0:
        assert chunksize is not None
        mistakes["chunk"]=mistakes["frame_number"]//chunksize
        print(mistakes)
        raise ValueError(f"""
        Mistakes: {mistakes}
        """)


def _assign_in_frame_indices_loop(data, chunksize, sorting_columns):
    """assign_in_frame_indices as it was, one frame at a time (the order of the frames matters when sorting on one column)"""
    fn_missing_index=data.loc[data["in_frame_index"].isna(), "frame_number"].drop_duplicates().values.tolist()
    counts=data.value_counts(["frame_number", "in_frame_index"])
    fn_duplicated_index=counts[counts>1].index.get_level_values("frame_number").values.tolist()
    fn_index=list(set(fn_missing_index + fn_duplicated_index))

    rows_to_annotate=data.loc[(data["frame_number"].isin(fn_index))]
    data_ok=data.drop(index=rows_to_annotate.index)

    new_rows=[]
    for frame_number in tqdm(fn_index, desc="Assign in frame index"):
        one_frame_data=rows_to_annotate.loc[rows_to_annotate["frame_number"]==frame_number].copy()
        one_frame_data["in_frame_index"]=np.arange(one_frame_data.shape[0])
        new_rows.append(one_frame_data)

    data=pd.concat([data_ok] + new_rows, axis=0)
    data.sort_values(sorting_columns, inplace=True)
    data.reset_index(drop=True, inplace=True)
    _raise_if_repeated_in_frame_index(data, chunksize)
    return data

def load_original_resolution(basedir):

    dbfile=get_dbfile(basedir)
    with sqlite3.connect(dbfile) as conn:
        original_resolution=pd.read_sql_query(sql="SELECT value FROM METADATA WHERE field IN ('frame_width', 'frame_height');", con=conn).values.flatten().tolist()
        original_resolution=[int(e) for e in original_resolution]

    # enforce square frames
    if original_resolution[0]!=original_resolution[1]:
        logger.warning("Non-square frame detected in METADATA. Correcting")
        original_resolution=[min(original_resolution), min(original_resolution)]
    return original_resolution

def load_tracking_data(basedir, frame_numbers):
    dbfile=get_dbfile(basedir)
    frame_numbers_str="(" + ",".join([str(fn) for fn in frame_numbers]) + ")"
    with sqlite3.connect(dbfile) as conn:
        roi0=pd.read_sql_query(sql=f"SELECT * FROM ROI_0 WHERE frame_number IN {frame_numbers_str};", con=conn)
        ident=pd.read_sql_query(sql=f"SELECT * FROM IDENTITY WHERE frame_number IN {frame_numbers_str};", con=conn)
    tracking_data=roi0.drop("id", axis=1).merge(ident.drop("id", axis=1), on=["frame_number", "in_frame_index"])
    return tracking_data

LOAD_N_JOBS = min(8, os.cpu_count() or 1)


def _read_table_part(task):
    """Rows of one frame interval [first, last) of a table, as pd.read_sql_query gives them"""
    dbfile, table, first, last = task
    with sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True) as conn:
        cursor=conn.execute(f"SELECT * FROM {table} WHERE frame_number >= ? AND frame_number < ?;", (first, last))
        columns=[col[0] for col in cursor.description]
        rows=cursor.fetchall()
    # same as pd.read_sql_query (pandas.io.sql._wrap_result)
    return pd.DataFrame.from_records(rows, columns=columns, coerce_float=True)


def _uses_frame_number_index(conn, table, first, last):
    """
    The query of the whole interval walks an index on frame_number, so its rows come by frame_number
    (and by rowid within a frame): reading consecutive intervals and concatenating them gives the same rows in the same order
    """
    plan=conn.execute(
        f"EXPLAIN QUERY PLAN SELECT * FROM {table} WHERE frame_number >= ? AND frame_number < ?;", (first, last)
    ).fetchall()
    details=" ".join(str(row[-1]) for row in plan)
    if "USING INDEX" not in details or "frame_number" not in details or len(plan)!=1:
        return False
    index=details.split("USING INDEX ")[1].split(" ")[0]
    columns=[row[2] for row in conn.execute(f"PRAGMA index_info({index});")]
    return len(columns)>0 and columns[0]=="frame_number"


def _concat_parts(parts):
    """
    pd.concat of the parts, or None when the result could differ from reading the whole interval at once
    (pandas infers each column's dtype from the values: a part can infer object or int where the whole would infer float)
    """
    parts=[part for part in parts if part.shape[0]>0]
    if not parts:
        return None
    for column in parts[0].columns:
        dtypes={part[column].dtype for part in parts}
        if len(dtypes)==1:
            continue
        # int64 and float64 (a part with NULLs) concatenate to float64, which the whole interval gives too
        if dtypes=={np.dtype("int64"), np.dtype("float64")}:
            continue
        return None
    return pd.concat(parts, axis=0, ignore_index=True)


def read_table_by_frames(dbfile, table, first_frame_number, last_frame_number, n_jobs=None):
    """
    SELECT * FROM table WHERE frame_number >= first_frame_number AND frame_number < last_frame_number,
    as pd.read_sql_query returns it (same rows, order, columns, dtypes and values), read in n_jobs processes
    (each reads a range of frames). Falls back to one pd.read_sql_query when that cannot be guaranteed.
    """
    if n_jobs is None:
        n_jobs=int(os.environ.get("INTEGRATE_LOAD_N_JOBS", LOAD_N_JOBS))

    query=f"SELECT * FROM {table} WHERE frame_number >= {first_frame_number} AND frame_number < {last_frame_number};"

    with sqlite3.connect(dbfile) as conn:
        parallel=n_jobs>1 and _uses_frame_number_index(conn, table, first_frame_number, last_frame_number)
        if parallel:
            lo, hi=conn.execute(
                f"SELECT MIN(frame_number), MAX(frame_number) FROM {table} WHERE frame_number >= ? AND frame_number < ?;",
                (first_frame_number, last_frame_number)
            ).fetchone()
            parallel=lo is not None and hi > lo

    if parallel:
        bounds=np.unique(np.linspace(lo, hi+1, n_jobs+1).astype(np.int64))
        tasks=[(dbfile, table, int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]
        import multiprocessing
        with multiprocessing.get_context("fork").Pool(len(tasks)) as pool:
            parts=pool.map(_read_table_part, tasks)
        data=_concat_parts(parts)
        if data is not None:
            return data
        logger.debug("%s: the parts infer different dtypes, reading it in one query", table)

    with sqlite3.connect(dbfile) as conn:
        return pd.read_sql_query(sql=query, con=conn)


def load_machine_data(basedir, where="", first_frame_number=None, last_frame_number=None):
    """
    ROI_0 and IDENTITY rows of the frames selected by where,
    or (faster, read in parallel) of the frames first_frame_number <= frame_number < last_frame_number
    """
    dbfile=get_dbfile(basedir)
    if first_frame_number is not None and last_frame_number is not None and np.isfinite(last_frame_number):
        roi_0_table=read_table_by_frames(dbfile, "ROI_0", int(first_frame_number), int(last_frame_number))
        identity_table=read_table_by_frames(dbfile, "IDENTITY", int(first_frame_number), int(last_frame_number))
        roi_0_table.loc[roi_0_table["class_name"].isna(), "class_name"] = "undefined"
        return identity_table, roi_0_table

    with sqlite3.connect(dbfile) as conn:
        cmd=f"SELECT * FROM ROI_0 {where};"
        logger.debug(cmd)
        roi_0_table=pd.read_sql_query(sql=cmd, con=conn)
        logger.debug("Done")

        cmd=f"SELECT * FROM IDENTITY {where};"
        logger.debug(cmd)
        identity_table=pd.read_sql_query(sql=cmd, con=conn)
        logger.debug("Done")

    roi_0_table.loc[roi_0_table["class_name"].isna(), "class_name"] = "undefined"
    return identity_table, roi_0_table

def annotate_crossings(ident, roi0, crossings):
    ident_crossings=ident.groupby(["frame_number", "in_frame_index"]).size().reset_index()
    ident_crossings.columns=["frame_number", "in_frame_index", "size"]
    ident_crossings["is_a_crossing"]=False
    ident_crossings.loc[
        ident_crossings["size"]>1,
        "is_a_crossing"
    ]=True
    ident=ident.merge(ident_crossings[["frame_number", "in_frame_index", "is_a_crossing"]], on=["frame_number", "in_frame_index"])
    return ident


def select_zt(data, chunksize, min_t, max_t):
    chunk_time=pd.read_csv("2024-02-10_validation-videos_0.1/chunk_time.csv", index_col=0)
    data["chunk"]=data["frame_number"]//chunksize
    data=data.drop("zt", axis=1, errors="ignore").merge(chunk_time[["chunk", "zt"]], on="chunk")
    data=data.loc[(data["zt"]>=min_t/3600)&(data["zt"]<max_t/3600)]
    return data

