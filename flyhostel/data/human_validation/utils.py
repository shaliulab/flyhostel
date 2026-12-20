import os.path
import logging
import sqlite3
import pandas as pd
import numpy as np
from flyhostel.utils import (
    get_basedir,
    get_dbfile,
    get_chunksize,
    get_number_of_animals,
)
import joblib
from flyhostel.data.human_validation.set_0_identity import set_0_identity_to_negative, set_0_identity_to_negative_inplace
from flyhostel.utils.utils import (
    get_first_frame,
    get_last_frame,
    get_experiment_identifier
)
from flyhostel.utils.cvat import (
    experiment_is_validated,
)

logger=logging.getLogger()
TRACKING_FIELDS=["modified", "fragment", "x", "y"]


def use_loops():
    """FLYHOSTEL_VALIDATION_LOOPS=1: make-identogram and auto-annotate-qc run their former per-row / per-frame / per-pair
    loops instead of the numpy versions that replaced them (same results, kept to compare and as a way back)"""
    return os.environ.get("FLYHOSTEL_VALIDATION_LOOPS", "0")=="1"

FIELD="local_identity"


def check_if_validated(dbfile):

    with sqlite3.connect(dbfile) as conn:
        cur=conn.cursor()
        cur.execute(
            """SELECT name FROM sqlite_master  
            WHERE type='table';"""
        )
        tables=[value[0] for value in cur.fetchall()]

        if "IDENTITY_VAL" in tables:
            return "_VAL"
        else:
            return ""

def get_identity(dbfile, local_identity, chunk):
    experiment=get_experiment_identifier(os.path.dirname(dbfile))
    number_of_animals=get_number_of_animals(experiment)

    if number_of_animals==1:
        identity="0"
        validated=True
        
    elif experiment_is_validated(experiment):
        if "_VAL" == check_if_validated(dbfile):
            validated=True
            concatenation_table="CONCATENATION_VAL"
        else:
            logger.warning("%s not validated", dbfile)
            validated=False
            concatenation_table="CONCATENATION"
        with sqlite3.connect(dbfile) as conn:
            sql=f"SELECT identity FROM {concatenation_table} WHERE chunk = {chunk} AND local_identity = {local_identity};"
            identity=str(pd.read_sql(con=conn, sql=sql).iloc[0].item())
    else:
        identity="0"
        validated=False

    return identity, validated


def load_store_index(conn, min_frame_number=None, max_frame_number=None):
    where_statement=write_where_statement(min_frame_number, max_frame_number)
    store_index=pd.read_sql_query(con=conn, sql=f"SELECT * FROM STORE_INDEX {where_statement}")
    return store_index

def write_where_statement(min_frame_number, max_frame_number):
    min_statement=None
    max_statement=None

    if min_frame_number is not None:
        min_statement=f"frame_number >= {min_frame_number}"
    if max_frame_number is not None:
        max_statement=f"frame_number < {max_frame_number}"
    
    if min_statement is None and max_statement is None:
        return ""
    else:
        parts=[part for part in [min_statement, max_statement] if part is not None]
        statement="WHERE " + " AND ".join(parts)
        return statement


def load_identity(conn, min_frame_number=None, max_frame_number=None):
    where_statement=write_where_statement(min_frame_number, max_frame_number)
    identity=pd.read_sql_query(
        con=conn, sql=f"SELECT * FROM IDENTITY {where_statement};"
    )
    return identity

def load_roi0(conn, tracking_fields, min_frame_number=None, max_frame_number=None):
    where_statement=write_where_statement(min_frame_number, max_frame_number)
    roi0=pd.read_sql_query(
        con=conn, sql=f"""
        SELECT frame_number, in_frame_index, {','.join(tracking_fields)} FROM ROI_0 {where_statement};
    """)
    return roi0


def load_data(experiment, tracking_fields, min_frame_number=None, max_frame_number=None):
    """
    Load segmentation and identification data as produced by the idtracker.ai pipeline

    Return

        data (pd.DataFrame): One row per frame and animal, with features:
            frame_number
            identity
            local_identity
            in_frame_index
            t                    - time since experiment start? (not since ZT0) in seconds
        as well as what is passed in tracking_fields
    """

    dbfile = get_dbfile(get_basedir(experiment))
    chunksize=get_chunksize(dbfile=dbfile)
    return _load_range(dbfile, tracking_fields, chunksize, min_frame_number, max_frame_number)


def _load_range(dbfile, tracking_fields, chunksize, min_frame_number, max_frame_number):
    """load_data of the frames min_frame_number .. max_frame_number-1 (all frames with None)"""
    with sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True) as conn:
        logger.debug("Loading from %s - IDENTITY", dbfile)
        identity=load_identity(conn,
            min_frame_number=min_frame_number,
            max_frame_number=max_frame_number
        )
        logger.debug("Loading from %s - ROI_0", dbfile)
        roi0=load_roi0(
            conn, tracking_fields=tracking_fields,
            min_frame_number=min_frame_number,
            max_frame_number=max_frame_number
        )

        logger.debug("Loading from %s - STORE_INDEX", dbfile)
        store_index=load_store_index(conn,
            min_frame_number=min_frame_number,
            max_frame_number=max_frame_number
        )

    store_index["t"]=store_index["frame_time"]/1000
    data=identity.merge(roi0, on=["frame_number", "in_frame_index"]).sort_values(["frame_number", "fragment"])
    data["chunk"]=data["frame_number"]//chunksize
    data["frame_idx"]=data["frame_number"]%chunksize

    # Annotate time of frame number
    data=data.merge(store_index[["frame_number", "t"]], on=["frame_number"])
    return data


def load_data_parallel(experiment, tracking_fields, min_frame_number, max_frame_number, n_jobs=1, chunks_per_part=10):
    """
    load_data read in parts of chunks_per_part chunks by n_jobs processes: the same table, row for row (a row joins
    only rows of its frame and the multi-column sort is stable). A part with only NULLs in a column gives it the type
    object (None), where the whole read gave float64 (NaN): such a column is given float64 back.
    """
    dbfile = get_dbfile(get_basedir(experiment))
    chunksize=get_chunksize(dbfile=dbfile)
    step=int(chunksize)*chunks_per_part
    edges=list(range(min_frame_number - min_frame_number % step + step, max_frame_number, step))
    bounds=[min_frame_number] + edges + [max_frame_number]
    ranges=list(zip(bounds[:-1], bounds[1:]))
    n_jobs=max(1, min(joblib.effective_n_jobs(n_jobs), len(ranges)))
    parts=joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_load_range)(dbfile, tracking_fields, chunksize, first, last) for first, last in ranges
    )
    data=pd.concat(parts, axis=0, ignore_index=True)
    for column in data.columns:
        if data[column].dtype == object:
            values=data[column].dropna()
            if len(values) and values.map(lambda v: isinstance(v, (int, float, np.integer, np.floating))).all():
                data[column]=data[column].astype(np.float64)
    return data


def annotate_nan_frames(df,  min_frame_number, max_frame_number, chunksize):
    index=pd.DataFrame({"frame_number": np.arange(min_frame_number, max_frame_number)})
    df["missing_flies"]=False
    df=index.merge(df, on="frame_number", how="left")
    df.loc[df["missing_flies"].isna(), "missing_flies"]=True
    df.loc[df["missing_flies"], "x"]=0
    df.loc[df["missing_flies"], "y"]=0
    df.loc[df["missing_flies"], "local_identity"]=0
    df.loc[df["missing_flies"], "in_frame_index"]=0
    df.loc[df["missing_flies"], "frame_idx"]=df.loc[df["missing_flies"], "frame_number"]%chunksize
    df.loc[df["missing_flies"], "chunk"]=df.loc[df["missing_flies"], "frame_number"]//chunksize
    df["t"].interpolate(inplace=True, method="linear", limit_direction="both")
    return df

def generate_label(df):
    # Generate label for identogram

    df["label"]=df["local_identity"].astype("string")
    df_0=df.loc[df["local_identity"]==0]
    df_0["label"]=[f"fragment_{row['fragment']}" for _, row in df_0.iterrows()]

    df=pd.concat([
        df.loc[df["local_identity"]!=0],
        df_0
    ], axis=0).sort_values(["frame_number", "local_identity"])

    return df

def load_tracking_data(
        experiment,
        folder,
        min_frame_number=None,
        max_frame_number=None,
        n_jobs=1, cache=True
    ):

    output_path_feather_df=os.path.join(folder, experiment + f"_tracking_data.feather")

    chunksize=get_chunksize(experiment)
    dbfile=get_dbfile(get_basedir(experiment))

    if min_frame_number is None:
        min_frame_number=get_first_frame(dbfile)

    if max_frame_number is None:
        max_frame_number=get_last_frame(dbfile)
        
    if os.path.exists(output_path_feather_df) and cache:
        logger.debug("Loading %s", output_path_feather_df)
        df=pd.read_feather(output_path_feather_df)
        if min_frame_number is not None:
            df=df.loc[(df["frame_number"] >= min_frame_number)]
        if max_frame_number is not None:
            df=df.loc[(df["frame_number"] < max_frame_number)]
    else:
        os.makedirs(folder, exist_ok=True)
        if use_loops():
            df=load_data(
                experiment, TRACKING_FIELDS,
                min_frame_number=min_frame_number,
                max_frame_number=max_frame_number
            )
            df = set_0_identity_to_negative(df.copy(), field=FIELD, n_jobs=n_jobs)
        else:
            # the same table, read by n_jobs processes, and its local identities 0 numbered without a loop per row
            df=load_data_parallel(experiment, TRACKING_FIELDS, min_frame_number, max_frame_number, n_jobs=n_jobs)
            df = set_0_identity_to_negative_inplace(df, field=FIELD)
        if cache:
            df.reset_index(drop=True).to_feather(output_path_feather_df)

    # handle frames where no fly is detected
    # such frames may be "invisible" in the dataset
    # because there is no animal found.
    # To make them visible, I need to create one row per such frame
    # where identity lcoal identity x a nd y ares set to NaN
    # Then, the all_id_expected_qc can flag it as problematic
    df=annotate_nan_frames(df, min_frame_number, max_frame_number, chunksize)
    return df


def frame_slices(df, firsts, lasts):
    """
    For each inclusive range [first, last] of frame numbers, the rows of df in it, in df's order and with its index:
    what df.loc[(df["frame_number"] >= first) & (df["frame_number"] <= last)] gives. When df is sorted by frame_number
    (as load_tracking_data returns it) the rows are found by bisection, instead of a scan of the whole table per range
    (make-identogram and auto-annotate-qc did one per scene: ~18 min each on an 18X night); else with those masks.
    """
    frame_number=df["frame_number"].values
    firsts=np.asarray(firsts)
    lasts=np.asarray(lasts)
    if len(frame_number) > 1 and not (frame_number[1:] >= frame_number[:-1]).all():
        return [df.loc[(df["frame_number"] >= first) & (df["frame_number"] <= last)] for first, last in zip(firsts, lasts)]
    starts=np.searchsorted(frame_number, firsts, side="left")
    ends=np.searchsorted(frame_number, lasts, side="right")
    return [df.iloc[start:max(start, end)] for start, end in zip(starts, ends)]
