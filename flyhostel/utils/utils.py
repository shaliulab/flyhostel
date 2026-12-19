from flyhostel import lab_paths
import time
import json
import logging
import os.path
import yaml
import re
import datetime
import io
import shutil
import glob
import sys
import sqlite3
import joblib
from confapp import conf
import numpy as np
import pandas as pd
import cv2
from matplotlib import cm
logger=logging.getLogger(__name__)
from .cvat import get_basedir, get_dbfile, get_experiment_identifier
from .experiment import (
    match_experiment, parse_experiment_name, split_arena, experiment_to_relpath,
    get_id_prefix, make_id, experiment_from_id, normalize_arena, make_experiment_name,
)


if sys.version_info > (3, 8):
    import pickle
else:
    try:
        import pickle
    except:
        logger.warning("Python version < 3.8 detected. Loading pickle5 instead of pickle")
        import pickle5 as pickle


from flyhostel.constants import CONFIG_FILE, DEFAULT_CONFIG, ANALYSIS_FOLDER
from flyhostel.quantification.constants import TRAJECTORIES_SOURCE
logger = logging.getLogger(__name__)

def sort_ids(ids):
    return sorted(ids, key=lambda x: (x.split("_")[1], x.split("_")[0], x.split("_")[2]))


def get_spaced_colors_util(n, norm=False, black=True, cmap="jet"):
    RGB_tuples = cm.get_cmap(cmap)
    if norm:
        colors = [RGB_tuples(i / n) for i in range(n)]
    else:
        RGB_array = np.asarray([RGB_tuples(i / n) for i in range(n)])
        BRG_array = np.zeros(RGB_array.shape)
        BRG_array[:, 0] = RGB_array[:, 2]
        BRG_array[:, 1] = RGB_array[:, 1]
        BRG_array[:, 2] = RGB_array[:, 0]
        colors = [tuple(BRG_array[i, :] * 256) for i in range(n)]
    if black:
        black = (0.0, 0.0, 0.0)
        colors.insert(0, black)
    return colors




def get_pixels_per_mm_from_roi_width(experiment):
    raise NotImplementedError

def get_pixels_per_mm_from_metadata(experiment):
    dbfile=get_dbfile(get_basedir(experiment))
    return int(float(load_metadata_prop("pixels_per_cm", dbfile=dbfile))/10)

def get_pixels_per_mm(*args, **kwargs):
    return get_pixels_per_mm_from_metadata(*args, **kwargs)


def get_number_of_animals(experiment):
    """
    Return the number of animals tracked in the experiment

    In multi arena experiments (FlyHostel1_4X_2026-10-13_17-00-00_arena2) the NX token
    refers to the whole flyhostel, so the number of animals of the arena
    is read from its idtrackerai conf (or, if not available, from its dbfile)
    """
    tokens = experiment.split("_")

    try:
        token=tokens[1]
    except IndexError as error:
        logger.error("Cannot get number_of_animals for %s", experiment)
        raise error

    _, arena=split_arena(experiment)
    if arena is None:
        number_of_animals=int(token.rstrip("X"))
        return number_of_animals

    return get_number_of_animals_in_arena(experiment)


def get_number_of_animals_in_arena(experiment):
    basedir=get_basedir(experiment)
    conf_files=sorted(glob.glob(os.path.join(basedir, "20*.conf")))
    if conf_files:
        with open(conf_files[0], "r", encoding="utf8") as filehandle:
            idtrackerai_conf=yaml.load(filehandle, yaml.SafeLoader)
    else:
        dbfile=get_dbfile(basedir)
        idtrackerai_conf=json.loads(load_metadata_prop("idtrackerai_conf", dbfile=dbfile))

    return int(idtrackerai_conf["_number_of_animals"]["value"])

def get_zt_from_chunk(experiment, chunk, **kwargs):

    chunksize=get_chunksize(experiment)
    frame_number=chunk*chunksize
    dbfile=get_dbfile(get_basedir(experiment))

    with sqlite3.connect(dbfile) as connection:
        t=pd.read_sql(
            f"SELECT frame_time FROM STORE_INDEX WHERE frame_number = {frame_number}",
            con = connection 
        )["frame_time"].item()/1000 # s

    if get_number_of_animals(experiment)==1:
        identity=0
    else:
        identity=1 
    
    start_time=load_meta_info(dbfile, identity, **kwargs)["t_after_ref"]
    zt = round((start_time + t) / 3600, 2)
    return zt


def parse_zt0(value):
    """
    Time of the day of ZT0 (lights on), as HH:MM, HH:MM:SS or hours (float)
    Returns a datetime.timedelta since midnight
    """
    if isinstance(value, str):
        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                t=datetime.datetime.strptime(value, fmt)
                return datetime.timedelta(hours=t.hour, minutes=t.minute, seconds=t.second)
            except ValueError:
                pass
        try:
            value=float(value)
        except ValueError:
            raise ValueError(f"ZT0 must be HH:MM, HH:MM:SS or hours, got {value}")
    return datetime.timedelta(hours=float(value))


def _load_recording_start(basedir, dbfile=None):
    """
    created_utc of the recording and frame_time (ms) of its first frame
    Read from the dbfile if available, otherwise from the imgstore (metadata.yaml and first chunk .npz)
    """
    if dbfile is not None and os.path.exists(dbfile):
        with sqlite3.connect(dbfile) as conn:
            created=float(conn.execute("SELECT value FROM METADATA WHERE field = 'date_time';").fetchone()[0])
            first_frame_time=conn.execute(
                "SELECT frame_time FROM STORE_INDEX WHERE frame_number = (SELECT MIN(frame_number) FROM STORE_INDEX);"
            ).fetchone()[0]
        created=datetime.datetime.utcfromtimestamp(created)
    else:
        with open(os.path.join(basedir, "metadata.yaml"), "r", encoding="utf8") as filehandle:
            created_utc=yaml.load(filehandle, yaml.SafeLoader)["__store"]["created_utc"]
        created=datetime.datetime.strptime(str(created_utc).split(".")[0], "%Y-%m-%dT%H:%M:%S")
        chunk_files=sorted(glob.glob(os.path.join(basedir, "[0-9]" * 6 + ".npz")))
        if not chunk_files:
            raise ValueError(f"No chunk .npz files found in {basedir}")
        first_frame_time=np.load(chunk_files[0])["frame_time"][0]

    return created, float(first_frame_time)


def get_frame_time_origin(basedir, dbfile=None):
    """
    Time (UTC) at which frame_time = 0, i.e. the experiment start in the folder name (YYYY-MM-DD_HH-MM-SS)

    The recording starts some time after this origin (created_utc), and frame_time counts from the origin.
    If the folder name does not agree with created_utc and the first frame_time
    (e.g. the folder was renamed), fall back to created_utc rounded down to the hour
    """
    folder_start=get_experiment_start(basedir)
    try:
        created, first_frame_time=_load_recording_start(basedir, dbfile=dbfile)
    except Exception as error:
        logger.warning("Cannot check the start of %s against the recording (%s). Using the folder name", basedir, error)
        return folder_start

    recording_origin=created - datetime.timedelta(milliseconds=first_frame_time)
    if abs((recording_origin - folder_start).total_seconds()) < 3600:
        return folder_start

    origin=created.replace(minute=0, second=0, microsecond=0)
    logger.warning(
        "Folder name of %s (%s) does not match the recording (created %s, first frame at %.1f min). Using %s as start",
        basedir, folder_start, created, first_frame_time / 60000, origin
    )
    return origin


def get_zt0_ms(basedir, zt0, dbfile=None):
    """
    ms between the start of the experiment (see get_frame_time_origin) and the last ZT0 at or before it
    i.e. what to subtract from a frame_time to get the ZT in ms
    ZT is counted continuously from there, so ZT values above 24 refer to the following day(s)

    zt0 must be in the same timezone as the folder name (UTC)
    """
    experiment_start=get_frame_time_origin(basedir, dbfile=dbfile)
    zt0=datetime.datetime.combine(experiment_start.date(), datetime.time()) + parse_zt0(zt0)
    if zt0 > experiment_start:
        zt0 -= datetime.timedelta(days=1)
    return (zt0 - experiment_start).total_seconds() * 1000


def get_chunk_range_from_zt(basedir, zt0, start_zt=None, end_zt=None):
    """
    First and last chunk of an experiment that overlap a ZT interval

    The frame_time stored in each chunk's .npz (ms since the experiment start in the folder name)
    gives when each chunk was recorded.
    Shared with the idtrackerai pipeline (zt_chunk_range.py), so that the same ZT interval selects the same chunks

    Arguments:
        basedir (str): Folder of the experiment (.../YYYY-MM-DD_HH-MM-SS)
        zt0 (str, float): Time of day of ZT0, see parse_zt0
        start_zt (float): Hours since ZT0. If None, the first chunk is used
        end_zt (float): Hours since ZT0. If None, the last chunk is used
    Returns:
        start_chunk, end_chunk (int): Both included in the range
    """
    basedir=basedir.rstrip("/")
    zt0_ms=get_zt0_ms(basedir, zt0)

    chunk_files=sorted(glob.glob(os.path.join(basedir, "[0-9]" * 6 + ".npz")))
    if not chunk_files:
        raise ValueError(f"No chunk .npz files found in {basedir}")

    chunks=[]
    for path in chunk_files:
        frame_time=np.load(path)["frame_time"]
        chunks.append((int(os.path.basename(path)[:6]), frame_time[0], frame_time[-1]))

    start_chunk=chunks[0][0]
    if start_zt is not None:
        start_ms=zt0_ms + start_zt * 3600 * 1000
        after_start=[chunk for chunk, first, last in chunks if last >= start_ms]
        if not after_start:
            raise ValueError(f"No chunk in {basedir} reaches ZT{start_zt}")
        start_chunk=after_start[0]

    end_chunk=chunks[-1][0]
    if end_zt is not None:
        end_ms=zt0_ms + end_zt * 3600 * 1000
        before_end=[chunk for chunk, first, last in chunks if first < end_ms]
        if not before_end:
            raise ValueError(f"No chunk in {basedir} starts before ZT{end_zt}")
        end_chunk=before_end[-1]

    if start_chunk > end_chunk:
        raise ValueError(f"Empty chunk range for {basedir}: {start_chunk} > {end_chunk}")

    return start_chunk, end_chunk

def get_wavelet_downsample(experiment):
    DOWNSAMPLES={
        150: 5,
        47: 1,
    }
    return DOWNSAMPLES[int(get_framerate(experiment))]

def add_suffix(filename, suffix=""):

    if suffix != "":
        basename, ext = os.path.splitext(filename)
        filename = basename + "_" + suffix + ext
    
    return filename

ARENA_SQUARE_WIDTH=260

def get_square_width(experiment):
    """
    Side (pixels) of the square cut around each fly for pose estimation, which
    also places its pose back in the frame.
    Flies of an arena (multi-arena recordings) get a wider square: the pose model
    misses body parts near the edge of a 200 px one (e.g. the head)
    """
    _, arena=split_arena(experiment)
    if arena is not None:
        return ARENA_SQUARE_WIDTH

    pixels_per_mm=get_pixels_per_mm(experiment)
    if pixels_per_mm < 25:
        return 100
    else:
        return 200


def get_square_height(*args, **kwargs):
    return get_square_width(*args, **kwargs)


def load_config(path=CONFIG_FILE):

    if not os.path.exists(path):
        config = DEFAULT_CONFIG
        os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
        os.makedirs(config["videos"]["folder"], exist_ok=True)

        try:
            with open(path, "w") as fh:
                json.dump(config, fh)
                logger.warning(
                    f"Saving configuration below to {path}"\
                    f" {config}"
                )
        except Exception as error:
            logger.error(
                "Cannot save configuration to {path}"\
                " Please make sure the file exists and it's writable"
            )
    
    else:
        with open(path, "r") as fh:
            config = json.load(fh)
        
    return config


def copy_files_to_store(imgstore_folder, files, overwrite=False, n_jobs=None):

    trajectories_source_path = os.path.join(imgstore_folder, f"{TRAJECTORIES_SOURCE}.pkl")

    trajectories_source={}

    if os.path.exists(trajectories_source_path):
        with open(trajectories_source_path, "rb") as filehandle:
            trajectories_source.update(pickle.load(filehandle))


    if n_jobs is None:
        n_jobs = conf.NUMBER_OF_JOBS_FOR_COPYING_TRAJECTORIES

    output = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(copy_file_to_store)(
            file, imgstore_folder, overwrite, trajectories_source_path
        ) for file in files
    )

    trajectories_source.update({k: v for k, v in output})

    with open(trajectories_source_path, "wb") as filehandle:
        pickle.dump(trajectories_source, filehandle)

    with open(trajectories_source_path.replace(".pkl", ".yml"), "w") as filehandle:
        yaml.dump(trajectories_source, filehandle)


def copy_file_to_store(file, imgstore_folder, overwrite, trajectories_source_path):

    # NOTE
    # some_folder/session_N/trajectories/trajectories.npy
    session = file.split("/")[::-1][2]
    chunk = int(session.replace("session_", ""))

    dest_filename = str(chunk).zfill(6) + ".npy"
    dest_path = os.path.join(imgstore_folder, dest_filename)

    file_exists = os.path.exists(dest_path)

    if not file_exists:
        clean_copy(file, dest_path)
    elif os.path.getmtime(dest_path) >= os.path.getmtime(file):
        logger.debug(f"{file} is updated")
    else:
        if overwrite:
            clean_copy(file, dest_path)
        else:
            logger.debug(f"{dest_path} exists. Not overwriting")
        
    return file, os.path.basename(dest_path)



def raw_copy(file, dest_path):
    shutil.copy(file, dest_path)

def find_chunk_from_filename(file):
    match=int(re.search("session_(\\d{6})", file).group(1))
    return match

def find_start_and_end_of_chunk(session_folder, chunk):

    with sqlite3.connect(os.path.join(session_folder, "..", "..", "index.db")) as con:
            cur = con.cursor()
            cur.execute(f"SELECT frame_number FROM frames WHERE chunk={chunk};")
            start= cur.fetchone()[0]
            end = cur.fetchall()[-1][0]

    return start, end



def clean_copy(file, dest_path):

    data=np.load(file, allow_pickle=True).item()._trajectories

    if "chunk" in data:
        chunk = data["chunk"]
    else:
        logger.warning(f"Trajectories file {file} does not carry the source chunk")
        chunk = find_chunk_from_filename(file)
        data["chunk"] = chunk

    #logger.info(f"Copying {file} --> {dest_path}")
    print(f"Copying {file} --> {dest_path}")
    np.save(dest_path, data, allow_pickle=True)



def get_sqlite_file(animal):

    logger.warning("Deprecated. Please replace with get_dbfile")

    experiment = match_experiment(animal)
    if experiment is None:
        tokens = animal.split("_")[:4]
        experiment = "_".join(tokens)
    sqlite_files = glob.glob(f"{os.environ['FLYHOSTEL_VIDEOS']}/{experiment_to_relpath(experiment)}/{experiment}.db")
    assert len(sqlite_files) == 1
    sqlite_file=sqlite_files[0]

    assert os.path.exists(sqlite_file)
    return sqlite_file

def load_metadata_prop(prop, animal=None, dbfile=None):

    if dbfile is None:
        dbfile = get_sqlite_file(animal)

    try:
        with sqlite3.connect(dbfile) as connection:
            cursor = connection.cursor()
            cursor.execute(f"SELECT value FROM METADATA WHERE field = '{prop}';")
            prop = cursor.fetchone()[0]
    except sqlite3.OperationalError as error:
        logger.error("%s METADATA table cannot be read". dbfile)
        raise error
    else:
        return prop
    
def get_wavelet_profile(experiment):
    framerate=get_framerate(experiment)
    PROFILES={150: "default", 47: "highres", 47.1: "highres2"}
    return PROFILES[framerate]


def get_framerate(experiment):
    dbfile=get_dbfile(get_basedir(experiment))
    try:
        return float(load_metadata_prop("framerate", dbfile=dbfile))
    except sqlite3.DatabaseError as error:
        logger.error(error)
        basedir=get_basedir(experiment)
        with open(f"{basedir}/metadata.yaml", "r") as handle:
            metadata=yaml.load(handle, yaml.SafeLoader)["__store"]
        return metadata["framerate"]


def get_resolution(experiment):
    basedir=get_basedir(experiment)
    videos=glob.glob(f"{basedir}/*.mp4")
    assert len(videos)>0
    cap=cv2.VideoCapture(videos[0])
    width, height = (cap.get(3), cap.get(4))
    cap.release()
    return width, height


def get_partition_size(experiment):
    return int(
        100 * np.floor(get_framerate(experiment)*3600 / 100)
    )

class IncompleteDatabaseError(ValueError):
    """Raised when a FlyHostel .db file is missing data that should have been exported into it"""


def load_roi_width(dbfile):
    try:
        with sqlite3.connect(dbfile) as conn:
            cursor=conn.cursor()
            cursor.execute("SELECT w, h FROM ROI_MAP;")
            rows = cursor.fetchall()
    except sqlite3.OperationalError as error:
        logger.error("%s ROI_MAP table cannot be read", dbfile)
        raise error

    if len(rows) != 1:
        raise IncompleteDatabaseError(
            f"ROI_MAP table in {os.path.realpath(dbfile)} has {len(rows)} rows (expected exactly 1). "
            "The arena ROI was not exported into the database, which usually means the dbfile export "
            "(python -m flyhostel.data.sqlite3) did not finish, or the idtrackerai ROI was not available when it ran. "
            "Re-run the export for this experiment and try again."
        )

    roi_width, roi_height = rows[0]
    return max(int(roi_width), int(roi_height))


def parse_identity(id):
    return int(id.split("|")[1])


def get_local_identities_from_experiment(experiment, frame_number):
    """
    identity and local_identity of every animal in the chunk of frame_number

    Read from CONCATENATION_VAL when it covers the chunk (human validated experiments
    often validate only some chunks), else from CONCATENATION, else from IDENTITY.
    Single animal experiments use IDENTITY (identity 0), as FlyHostelLoader does:
    their CONCATENATION table numbers the fly 1
    """
    dbfile=get_dbfile(get_basedir(experiment))
    concatenation_tables=["CONCATENATION_VAL"]
    if get_number_of_animals(experiment) > 1:
        concatenation_tables.append("CONCATENATION")
    for concatenation_table in concatenation_tables:
        try:
            table=get_local_identities_v2(dbfile, [frame_number], concatenation_table=concatenation_table)
        except sqlite3.OperationalError:
            continue
        if table.shape[0] > 0:
            return table
    return get_local_identities_v1(dbfile, [frame_number])


def get_local_identities_v1(dbfile, frame_numbers, identity_table="IDENTITY"):
    chunksize=get_chunksize(dbfile=dbfile)

    with sqlite3.connect(dbfile) as conn:
        cursor = conn.cursor()
        query = "SELECT frame_number, identity, local_identity FROM {} WHERE frame_number IN ({})".format(
            identity_table,
            ','.join(['?'] * len(frame_numbers))
        )
        cursor.execute(query, frame_numbers)
        
        table = cursor.fetchall()
    
    table=pd.DataFrame.from_records(table, columns=["frame_number", "identity", "local_identity"])
    table["chunk"]=table["frame_number"]//chunksize
    
    return table

def get_local_identities_v2(dbfile, frame_numbers=None, concatenation_table=None):
    chunksize=get_chunksize(dbfile=dbfile)

    if frame_numbers is not None:
        chunks=(np.array(frame_numbers)//chunksize).tolist()
    else:
        chunks=None

    if concatenation_table is None:
        concatenation_table="CONCATENATION_VAL"

    with sqlite3.connect(dbfile) as conn:
        cursor = conn.cursor()
        query = f"SELECT id, chunk, identity, local_identity FROM {concatenation_table};"
        cursor.execute(query)
        table = cursor.fetchall()
    
    table=pd.DataFrame.from_records(table, columns=["id", "chunk", "identity", "local_identity"])
    table["local_identity"]=table["local_identity"].astype(np.int32)
    table["identity"]=table["identity"].astype(np.int32)
    
    
    if chunks is not None:
        table=table.loc[table["chunk"].isin(chunks)]
    
    table["frame_number"]=table["chunk"]*chunksize

    return table


def get_local_identities(dbfile, *args, **kwargs):
    try:
        return get_local_identities_v2(dbfile, *args, **kwargs)
    except sqlite3.OperationalError as error:
        logger.debug("%s is not human validated", dbfile)
        logger.debug(error)
        return get_local_identities_v1(dbfile, *args, **kwargs)


def annotate_local_identity(df, experiment):
    """
    Add a new column local_identity based on the experiemnt+identity+frame_number link
    """
    assert "chunk" in df.columns
    assert "identity" in df.columns
    assert "frame_number" in df.columns   

    dbfile=get_dbfile(get_basedir(experiment))
    
    local_identity_index=get_local_identities(dbfile, df["frame_number"])[["identity", "chunk", "local_identity"]]
    df=df.merge(local_identity_index, on=["chunk", "identity"], how="left")
    return df

def get_chunksize(experiment=None, dbfile=None):

    if dbfile is None:
        assert experiment is not None
        dbfile = get_dbfile(get_basedir(experiment))

    with sqlite3.connect(dbfile) as conn:
        cursor=conn.cursor()
        cursor.execute(f"SELECT value FROM METADATA WHERE field = 'chunksize';",)
        chunksize = int(float(cursor.fetchone()[0]))
    return chunksize

def get_single_animal_video(basedir, frame_number, table, identity, chunksize):
    """
    
    table: data frame containing columns frame_number, identity, local_identity
    """
    assert os.path.isdir(basedir)
    chunk = frame_number // chunksize
    table_current_frame = table.loc[(table["frame_number"] == frame_number)]

    local_identity = table_current_frame.loc[table_current_frame["identity"] == identity, "local_identity"]
    if local_identity.shape[0] == 0:
        single_animal_video=None
    else:
        local_identity=local_identity.item()
        single_animal_video = os.path.join(basedir, "flyhostel", "single_animal", str(local_identity).zfill(3), str(chunk).zfill(6) + ".mp4")
    
    if single_animal_video is None:
        logger.warning("identity %s not found in chunk %s", identity, chunk)
    
    return single_animal_video


def restore_cache(path):
    if os.path.exists(path):
        logger.debug("Loading ---> %s", path)
        before=time.time()
        try:
            with open(path, "rb") as handle:
                out=pickle.load(handle)
        except:
            return False, None
        after=time.time()
        logger.debug("Loading %s took %s seconds", path, after-before)
        

        return True, out
    else:
        return False, None

def save_cache(path, data):
    logger.debug(f"Caching ---> {path}")
    with open(path, "wb") as handle:
        pickle.dump(data, handle, protocol=4)


def annotate_time_in_dataset(dataset, index, t_column="t", t_after_ref=None):
    before=time.time()
    assert index is not None
    assert "frame_number" in dataset.columns

    if t_column in dataset.columns:
        dataset_without_t=dataset.drop(t_column, axis=1)
    else:
        dataset_without_t=dataset
    dataset=dataset_without_t.merge(index[["frame_number", t_column]], on=["frame_number"])
    if t_after_ref is not None and t_column == "frame_time":
        dataset["t"]=dataset[t_column]+t_after_ref
    after=time.time()
    logger.debug("annotate_time_in_dataset took %s seconds", after-before)
    return dataset


def establish_dataframe_framework(dt):

    try:
        import cudf
    except ModuleNotFoundError:
        cudf=None
        logger.debug("Cannot load cudf")


    if cudf is None:
        return pd
        #raise ModuleNotFoundError("cudf not installed")

    xf = pd if isinstance(dt, pd.DataFrame) else cudf if isinstance(dt, cudf.DataFrame) else None
    if xf is None:
        raise TypeError("dt must be either a pandas or cuDF DataFrame.")
    return xf


def get_first_frame(dbfile):

    chunksize=get_chunksize(dbfile=dbfile)
    with sqlite3.connect(dbfile) as conn:
        cursor=conn.cursor()
        cursor.execute("SELECT chunk FROM CONCATENATION LIMIT 1;")
        chunk=int(cursor.fetchone()[0])

    frame_number=chunk*chunksize
    return frame_number

def get_last_frame(dbfile):
    """
    First frame number after the end of the recording (the end of its last chunk)

    The last chunk is the last one in CONCATENATION, or the last one with tracking data in ROI_0 if that is later:
    the CONCATENATION table can miss the last chunk of the recording, whose flies are tracked all the same
    """

    chunksize=get_chunksize(dbfile=dbfile)
    with sqlite3.connect(dbfile) as conn:
        cursor=conn.cursor()
        cursor.execute("SELECT chunk FROM CONCATENATION ORDER BY chunk DESC LIMIT 1;")
        chunk=int(cursor.fetchone()[0])
        cursor.execute("SELECT MAX(frame_number) FROM ROI_0;")
        last_tracked=cursor.fetchone()[0]

    if last_tracked is not None:
        chunk=max(chunk, int(last_tracked)//chunksize)

    frame_number=(chunk+1)*chunksize
    return frame_number



def get_identities(experiment):
    number_of_animals=get_number_of_animals(experiment)
    if number_of_animals==1:
        identities=[0]
    else:
        identities=list(range(1, number_of_animals+1))
    
    return identities


def get_local_identity(dbfile, chunk, identity):
    table_name="CONCATENATION_VAL"

    with sqlite3.connect(dbfile) as conn:
        cursor=conn.cursor()
        cmd=f"SELECT local_identity FROM {table_name} WHERE identity = {identity} AND chunk = {chunk};"
        print(cmd)
        cursor.execute(cmd)
        local_identity=int(cursor.fetchone()[0])
        return local_identity


def build_interaction_video_key(experiment, row, interaction_name="rejections"):
    return f"{experiment}_{interaction_name}" + \
        "_" + str(row["first_frame"]) + \
        "_" + str(row["last_frame_number"]) + \
        "_" + str(row["local_identity"]).zfill(3) + \
        "_" + str(row["identity"]).zfill(2)


def animal_to_id(individual):
    return get_id_prefix(match_experiment(individual)) + "|" + individual.split("__")[1]


def make_int_or_str(values):
    out=[]
    for val in values:
        try:
            out.append(str(int(val)))
        except ValueError:
            out.append(val)
    return out


def get_experiment_start(basedir):
    _DATETIME_DIR = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}")

    parts = os.path.normpath(basedir).split(os.sep)
    matches = [p for p in parts if _DATETIME_DIR.fullmatch(p)]

    if len(matches) == 0:
        raise ValueError(f"No folder matching YYYY-MM-DD_HH-MM-SS found in {basedir}")
    if len(matches) > 1:
        raise ValueError(f"Multiple datetime folders found in {basedir}: {matches}")

    return datetime.datetime.strptime(matches[0], "%Y-%m-%d_%H-%M-%S")


def load_metadata(dbfile, identity):
    assert os.path.exists(dbfile), f"{dbfile} does not exist"
    with sqlite3.connect(dbfile) as conn:
        metadata_str=pd.read_sql(sql="SELECT value FROM METADATA WHERE field = 'ethoscope_metadata'", con=conn)["value"].values.tolist()[0]

    metadata=pd.read_csv(io.StringIO(metadata_str)).iloc[:, 1:]

    try:
        metadata_single_animal=metadata.loc[metadata["identity"]==identity].copy()
        if metadata_single_animal.shape[0]==0:
            raise KeyError
    except KeyError:
        metadata_single_animal=metadata.loc[metadata["region_id"]==identity].copy()
    
    if metadata_single_animal.shape[0]!=1:
        logger.error("%s rows for identity %s in %s", metadata_single_animal.shape[0], identity, dbfile)
        raise Exception
 
    assert "identity" in metadata_single_animal.columns, f"identity column not found in metadata"
    metadata_single_animal["identity"]=make_int_or_str(metadata_single_animal["identity"])
    metadata_single_animal["region_id"]=make_int_or_str(metadata_single_animal["region_id"])
    metadata_single_animal["number_of_animals"]=make_int_or_str(metadata_single_animal["number_of_animals"])
    return metadata_single_animal

def load_reference_hour(dbfile, identity):
    """
    Lights-on hour (GMT) of the experiment: the reference_hour of the animal with this identity or,
    when no animal has it (identities are only written to the metadata once the experiment is validated),
    the reference_hour shared by all animals of the experiment
    """
    with sqlite3.connect(dbfile) as conn:
        metadata_str=pd.read_sql(sql="SELECT value FROM METADATA WHERE field = 'ethoscope_metadata'", con=conn)["value"].values.tolist()[0]
    metadata=pd.read_csv(io.StringIO(metadata_str))
    if (metadata["identity"].astype(str)==str(identity)).sum()==1 or (metadata["region_id"].astype(str)==str(identity)).sum()==1:
        return float(load_metadata(dbfile, identity)["reference_hour"].item())

    hours=metadata["reference_hour"].dropna().astype(float).unique()
    if len(hours)!=1:
        raise ValueError(f"Identity {identity} not in the metadata of {dbfile} and no single reference_hour to fall back to: {hours.tolist()}")
    return hours[0]


def load_meta_info(dbfile, identity, reference_hour=None):
    """
    Arguments:
        reference_hour (int): If provided, time sinc light onset (ZT0) in seconds
    Populate meta_info dictionary with keys:
    
    * t_after_ref: Number of seconds between the last ZT0 and the start time (see get_frame_time_origin). Add it to an imgstore timestamp to get the ZT time
    * start_time: Number of seconds between the same ZT0 and the creation of the recording (created_utc)
    """

    assert os.path.exists(dbfile), f"{dbfile} does not exist"
    basedir=os.path.dirname(os.path.abspath(dbfile))

    if reference_hour is None:
        reference_hour=load_reference_hour(dbfile, identity)*3600

    t_after_ref=-get_zt0_ms(basedir, reference_hour/3600, dbfile=dbfile)/1000
    created, _=_load_recording_start(basedir, dbfile=dbfile)
    created_after_origin=(created - get_frame_time_origin(basedir, dbfile=dbfile)).total_seconds()

    meta_info={"t_after_ref": t_after_ref, "start_time": t_after_ref + created_after_origin} # seconds
    return meta_info

    
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Union

import os
import shlex
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Union, Optional

import shlex
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class RsyncFailure(RuntimeError):
    returncode: int
    cmd: List[str]
    stdout: str = ""
    stderr: str = ""
    log_path: Optional[str] = None
    root: str = ""
    dest: str = ""
    n_files: int = 0
    sample_files: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        cmd_str = " ".join(shlex.quote(x) for x in self.cmd)
        parts = [
            "rsync failed with exit code {}".format(self.returncode),
            "Root: {}".format(self.root),
            "Dest: {}".format(self.dest),
            "Files listed: {}".format(self.n_files),
            "Command:\n  {}".format(cmd_str),
        ]

        if self.log_path:
            parts.append("Rsync log file: {}".format(self.log_path))

        if self.sample_files:
            parts.append(
                "Sample files (from --files-from):\n  {}".format("\n  ".join(self.sample_files))
            )

        if self.stderr.strip():
            parts.append("---- rsync stderr ----\n{}".format(self.stderr.rstrip()))
        if self.stdout.strip():
            parts.append("---- rsync stdout ----\n{}".format(self.stdout.rstrip()))

        return "\n".join(parts)

def rsync_files_from(
    files: Iterable[Union[str, os.PathLike]],
    path: Union[str, os.PathLike],
    *,
    dry_run: bool = False,
    progress: bool = False,
    very_verbose: bool = True,
    keep_log_on_success: bool = False,
) -> None:
    """
    Copy files to a local destination directory using rsync, preserving only the
    subpath after the `/./` marker.

    Example:
        "foo/bar/./baz/file1"  ->  "<path>/baz/file1"

    Supports mixed roots: different prefixes before `/./` are grouped and synced
    in separate rsync calls.

    On rsync failure, raises RsyncFailure containing the full command, exit code,
    stdout/stderr, and the path to an rsync log file.
    """
    dest = Path(path).expanduser()
    dest.mkdir(parents=True, exist_ok=True)

    marker = "/./"
    groups: dict[str, list[str]] = defaultdict(list)

    # Parse + group by root
    for f in files:
        s = os.fspath(f)
        if marker not in s:
            raise ValueError(f"Missing '{marker}' marker in path: {s!r}")

        root, rel = s.split(marker, 1)
        if not root:
            raise ValueError(f"Empty root (before '{marker}') in: {s!r}")
        if not rel:
            raise ValueError(f"Empty relative part (after '{marker}') in: {s!r}")

        rel = rel.lstrip("/")
        groups[root].append(f"./{rel}")

    # Run rsync per root
    for root, rel_paths in groups.items():
        root_path = Path(root).expanduser()
        if not root_path.is_dir():
            raise FileNotFoundError(f"Rsync root does not exist or is not a directory: {root_path}")

        payload = ("\0".join(rel_paths) + "\0").encode("utf-8")

        # Keep rsync log even if rsync fails, so you can inspect it.
        # Use delete=False and clean up manually on success if desired.
        with tempfile.NamedTemporaryFile(prefix="rsync_files_", suffix=".lst", delete=True) as tf, \
             tempfile.NamedTemporaryFile(prefix="rsync_", suffix=".log", delete=False) as logf:

            tf.write(payload)
            tf.flush()
            log_path = logf.name

            cmd = [
                "rsync",
                "-aR",                # archive + relative paths (honors ./ cut point)
                "--whole-file",       # faster for local copies (no delta algorithm)
                "--from0",
                f"--files-from={tf.name}",
                "--human-readable",
                "--stats",
                f"--log-file={log_path}",
                "--log-file-format=%t [%p] %o %f (%l bytes) %i %B",
            ]

            # Make rsync produce more diagnostics
            if very_verbose:
                cmd += ["-vv"]        # way more detail than -v
                # useful categories; add/remove as desired
                cmd += ["--info=flist2,name2,stats2,progress2"]
            elif progress:
                cmd += ["--info=progress2"]

            if dry_run:
                cmd += ["-n", "--itemize-changes"]

            cmd += [str(root_path) + "/", str(dest) + "/"]

            # Capture stdout/stderr so we can show them on failure.
            # Note: rsync uses stderr for progress/info; capturing is fine.
            proc = subprocess.run(
                cmd,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            if proc.returncode != 0:
                # show a small sample of file list (helps find a culprit path)
                sample = []
                if rel_paths:
                    # head/tail-ish sample without dumping thousands of entries
                    if len(rel_paths) <= 10:
                        sample = rel_paths
                    else:
                        sample = rel_paths[:5] + ["..."] + rel_paths[-5:]

                raise RsyncFailure(
                    returncode=proc.returncode,
                    cmd=cmd,
                    stdout=proc.stdout or "",
                    stderr=proc.stderr or "",
                    log_path=log_path,
                    root=str(root_path),
                    dest=str(dest),
                    n_files=len(rel_paths),
                    sample_files=sample,
                )

            # Clean up log if successful (optional)
            if not keep_log_on_success:
                try:
                    os.unlink(log_path)
                except OSError:
                    pass



def rsync_files_from_less_verbose(
    files: Iterable[Union[str, os.PathLike]],
    path: Union[str, os.PathLike],
    *,
    dry_run: bool = False,
    progress: bool = False,
) -> None:
    """
    Copy files to a local destination directory using rsync, preserving only the
    subpath after the `/./` marker.

    Example:
        "foo/bar/./baz/file1"  ->  "<path>/baz/file1"

    Supports mixed roots: different prefixes before `/./` are grouped and synced
    in separate rsync calls.
    """
    dest = Path(path).expanduser()
    dest.mkdir(parents=True, exist_ok=True)

    marker = "/./"
    groups: dict[str, list[str]] = defaultdict(list)

    # Parse + group by root
    for f in files:
        s = os.fspath(f)
        if marker not in s:
            raise ValueError(f"Missing '{marker}' marker in path: {s!r}")

        root, rel = s.split(marker, 1)
        if not root:
            raise ValueError(f"Empty root (before '{marker}') in: {s!r}")
        if not rel:
            raise ValueError(f"Empty relative part (after '{marker}') in: {s!r}")

        # Ensure rsync sees a relative path beginning with "./"
        rel = rel.lstrip("/")
        groups[root].append(f"./{rel}")

    # Run rsync per root
    for root, rel_paths in groups.items():
        root_path = Path(root).expanduser()
        if not root_path.is_dir():
            raise FileNotFoundError(f"Rsync root does not exist or is not a directory: {root_path}")

        # NUL-delimited file list for --from0
        payload = ("\0".join(rel_paths) + "\0").encode("utf-8")

        with tempfile.NamedTemporaryFile(prefix="rsync_files_", suffix=".lst", delete=True) as tf:
            tf.write(payload)
            tf.flush()

            cmd = [
                "rsync",
                "-aR",                  # archive + relative paths (honors ./ cut point)
                "--whole-file",          # faster for local copies (no delta algorithm)
                "--from0",
                f"--files-from={tf.name}",
            ]

            if progress:
                cmd += ["--info=progress2"]
            if dry_run:
                cmd += ["-n", "--itemize-changes"]

            # Trailing slashes matter:
            # source is "contents of root", destination is a directory
            cmd += [str(root_path) + "/", str(dest) + "/"]

            subprocess.run(cmd, check=True)


def dunder_to_slash(experiment):
    return experiment_to_relpath(experiment)

def prepare_batches(data, batch_size, n_jobs):

    n_windows=len(data)

    batches=[]
    if n_jobs>=1:
        n_batches=n_jobs
    else:
        n_cpus=joblib.cpu_count()
        n_batches=n_cpus+n_jobs

    n_batches=n_windows//batch_size + 1

    for j in range(n_batches):
        batches.append(
            data[j*batch_size:(j+1)*batch_size]
        )
    return batches

def safe_cudf(df, col_types=None):
    # Check each column's actual value types (not just dtype)
    for col in df.columns:
        if isinstance(df[col].dtype, np.dtype) and df[col].dtype.kind in "biufc":
            # numeric numpy dtypes hold one type of value: they cannot mix types
            continue
        types = df[col].map(type).unique()
        if len(types) > 1:
            print(f"\nColumn '{col}' has mixed types: {types}")
            # Find and print the offending rows
            type_series = df[col].map(type)
            type_series=type_series.loc[type_series!=None]
            dominant_type = type_series.value_counts().idxmax()
            mask = type_series != dominant_type
            print(f"    Dominant type: {dominant_type}")
            print(f"    Offending rows ({mask.sum()} total):")
            print(df[mask])
            if col == "class_name":
                selected=[isinstance(x, float) and ~np.isnan(x) for x in df[col]]
                print(df.loc[selected])



def build_ethoscope_id(row):
    ethoscope_number = row["machine_name"].replace("ETHOSCOPE_", "").zfill(3)
    return row["date"] + "_" + str(ethoscope_number) + "aad|" + str(row["region_id"]).zfill(2)

def build_experiment_from_meta(metadata):
    return "FlyHostel" + metadata["flyhostel_number"] + "_" + metadata["number_of_animals"].astype(str) + "X_" + metadata["flyhostel_date"] + "_" + metadata["flyhostel_time"]


def compute_heading(thorax, head):
    """Forward-facing heading (thorax->head), radians in [-pi, pi]."""
    v = head - thorax
    return np.arctan2(v[1], v[0])


def copy_file(src, dest, verbose=True, dry_run=False):

    if verbose:
        print(f"{src} --> {dest}")
    if not dry_run:
        shutil.copy(src, dest)



ANIMALS_CSV=lab_paths.ANIMALS_CSV
GROUPS_CSV=lab_paths.INTERACTION_INDEX_CSV

def load_experiments(
        number_of_animals=6, interactions=False,
        complete=True
    ):
    """
    Load experiment name for all experiments
    whose behavior and interaction pipelines are complete
    """
    metadata_beh=pd.read_csv(ANIMALS_CSV, header=None)
    metadata_beh.columns=["experiment", "basedir", "identity", "date_completed", "status", "select"]
    number_of_animals_per_experiment={
        experiment: get_number_of_animals(experiment)
        for experiment in metadata_beh["experiment"].unique()
    }
    metadata_beh["number_of_animals"]=metadata_beh["experiment"].map(number_of_animals_per_experiment)
    metadata_beh=metadata_beh.loc[metadata_beh["select"]=="SELECT"]
    metadata_inters=pd.read_csv(GROUPS_CSV, header=None)
    metadata_inters.columns=["basedir", "experiment", "number_of_animals", "status", "select"]
    metadata_inters=metadata_inters.loc[metadata_inters["select"]=="SELECT"]

    if number_of_animals>1 and interactions:
        metadata=metadata_inters[["experiment"]].merge(metadata_beh, on="experiment", how="inner")
    else:
        metadata=metadata_beh
    metadata.loc[(metadata["number_of_animals"]==1), "status"]="SELECT"
    metadata=metadata.loc[~(metadata["select"].isna())]
    metadata=metadata.loc[metadata["select"]=="SELECT"]

    if complete:
        index=metadata.groupby("experiment").apply(experiment_is_complete)
        experiments=index.loc[index==True].index
        metadata=metadata.loc[metadata["experiment"].isin(experiments)]



    experiments=metadata.loc[
        (metadata["number_of_animals"]==number_of_animals),
        "experiment"
    ].unique().tolist()

    return experiments


def experiment_is_homogenous(df, meta_vars=[]):
    test=True
    for col_name in meta_vars:
        test_ = len(df[col_name].unique())==1
        test=test and test_

    return test

def experiment_is_complete(df):
    number_of_animals=df["number_of_animals"].unique().tolist()
    assert len(number_of_animals)==1
    number_of_animals=int(number_of_animals[0])

    if "id" in df.columns:
        identity_column="id"
    else:
        identity_column="identity"
    n_ids = len(df[identity_column].unique())
    return number_of_animals==n_ids


def trim_dataset(df1, t_index):
    """
    Make sure there are no timestamps in df1
    less than the min in t_index
    or greater than the max in t_index
    """
    
    t_min=t_index["t"].min()
    t_max=t_index["t"].max()


    df1["__keep__"]=True
    df1.loc[(df1["t"] < t_min), "__keep__"]=False

    n_rows=(df1["__keep__"]==False).sum()
    if n_rows>0:
        print(f"load_data_for_social_regression: trimming {n_rows} rows from dataset before ZT = {t_min/3600}")
        df1=df1.loc[df1["__keep__"]==True]

    df1.loc[(df1["t"] > t_max), "__keep__"]=False
    n_rows=(df1["__keep__"]==False).sum()
    if n_rows>0:
        print(f"load_data_for_social_regression: trimming {n_rows} rows from dataset after ZT = {t_max/3600}")
        df1=df1.loc[df1["__keep__"]==True]

    del df1["__keep__"]
    return df1
