import logging
import collections
import joblib
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from flyhostel.utils import prepare_batches
from .constants import BATCH_SIZE, LOGFILE
from .qcs import (
    yolov7_qc,
    all_found_qc,
    all_id_expected_qc,
    first_frame_idx_qc,
    last_frame_idx_qc,
    inter_qc,
    INDICES
)

logger=logging.getLogger(__name__)

def all_qc_batch(all_windows, **kwargs):
    out=[]
    while len(all_windows)>0:
        consecutive_windows=all_windows.pop(0)
        out.append(unisex_qc(**consecutive_windows, **kwargs))

    qc=pd.DataFrame(out)
    return qc


def unisex_qc(i, number_of_animals, behavior_window, chunksize, window_before=None, logfile=None):
    """
    For every group of windows, verify:

        * That yolov7 was not used (potential AI mistake) in behavior_window
        * That all animals are found in behavior_window
        * That behavior_window is not in the first or last frame of a chunk
        * That there was no fragment change (potential errors) between the three windows
    """
    frame_number=int(behavior_window[0, INDICES["frame_number"]])

    yolov7_pass=yolov7_qc(behavior_window)
    all_found_pass=all_found_qc(behavior_window, number_of_animals)
    all_id_expected_pass=all_id_expected_qc(behavior_window, number_of_animals)
    first_frame_idx_pass=first_frame_idx_qc(behavior_window, chunksize)
    last_frame_idx_pass=last_frame_idx_qc(behavior_window, chunksize)

    if i == 0:
        inter_qc_pass=True
    else:
        inter_qc_pass=inter_qc(window_before=window_before, window=behavior_window)

    if i % 50000 == 0 and logfile is not None:
        with open(logfile, "w") as handle:
            handle.write(f"Last window: {i}\nLast frame number {frame_number}\n")

    qc = (
        # require yolov7 is not used
        yolov7_pass and
        # require all flies are found / segmented (even if the identity is not assigned)
        all_found_pass and
        # require fragments dont change
        inter_qc_pass and
        # require it is not first frame in chunk unless all animals have an identity
        (first_frame_idx_pass or all_id_expected_pass) and
        # require it is not last frame in chunk unless all animals have an identity
        (first_frame_idx_pass or all_id_expected_pass)
    )

    result={
        "frame_number": frame_number,
        "yolov7_qc": yolov7_pass,
        "all_found_qc": all_found_pass,
        "all_id_expected_qc": all_id_expected_pass,
        "first_frame_idx_qc": first_frame_idx_pass,
        "last_frame_idx_qc": last_frame_idx_pass,
        "inter_qc": inter_qc_pass,
        "qc": qc
    }

    return result


def generate_consecutive_windows(df):

    n_windows=df[["chunk", "frame_number"]].drop_duplicates().shape[0]
    # 0 local_identity
    # 1 identity
    # 2 chunk
    # 3 fragment
    # 4 modified
    # 5 frame_number
    # 6 x
    # 7 y
    FEATURES=["local_identity", "identity", "chunk", "fragment", "modified", "frame_number", "x", "y"]

    all_windows=df[FEATURES].groupby([
        "chunk", "frame_number"
    ]).__iter__()
    logger.debug("Generating %s windows", n_windows)

    output=[]
    _, window_after = next(all_windows)
    window_after=window_after.values.astype(np.int32)
    window_group=collections.deque([None, None, window_after])
    has_finished=False
    pb=tqdm(total=n_windows)
    i=0

    while not has_finished:
        try:
            _, window_after = next(all_windows)
            window_after=window_after.values.astype(np.int32)
            window_group.append(window_after)
        except StopIteration:
            has_finished=True
            window_group.append(None)

        window_group.popleft()
        output.append({
            "i": i,
            "window_before": window_group[0],
            "behavior_window": window_group[1],
            # "window_after": window_group[2],
        })
        pb.update(1)
        i+=1
    return output
    

def analyze_experiment(df, number_of_animals, chunksize, n_jobs=1):
    """
    Quality control (QC) of segmentation and identification (idtrackerai+yolov7) pipeline

    Arguments

        df (pd.DataFrame): One row per animal and bin, with columns
            local_identity
            identity
            chunk
            fragment
            modified
            frame_number
            x
            y
        chunksize (int): Number of frames in a flyhostel chunk
        For 150 FPS = 45000 in 5 minutes


    Works by producing windows of behavior
    A window consists of rows that come from the same frame
    This function 
    """

    logger.debug("Sorting data chronologically")
    df.sort_values(["chunk", "frame_number"], inplace=True)


    consecutive_windows=generate_consecutive_windows(df)
    batches=prepare_batches(consecutive_windows, BATCH_SIZE, n_jobs=n_jobs)
    
    logger.debug("Running QC using %s jobs in %s batches of size %s. Saving log to %s", n_jobs, len(batches), BATCH_SIZE, LOGFILE)
    # debug

    qc=joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(
            all_qc_batch
        )(
            batches[j],
            number_of_animals=number_of_animals,
            chunksize=chunksize,
            logfile=LOGFILE
        )
        for j in range(len(batches))
    )
    qc=pd.concat(qc, axis=0)
    return qc


QC_FEATURES=["local_identity", "identity", "chunk", "fragment", "modified", "frame_number", "x", "y"]
QC_COLUMNS=["frame_number", "yolov7_qc", "all_found_qc", "all_id_expected_qc", "first_frame_idx_qc", "last_frame_idx_qc",
            "inter_qc", "qc"]


def analyze_experiment_vectorized(df, number_of_animals, chunksize):
    """
    analyze_experiment's table (one row per frame, same columns, values and order) computed with numpy over the whole
    table instead of one Python call per frame (~3.5 min of a 6X night, ~8 min of an 18X).

    As generate_consecutive_windows, the values are cast to int32 first, so frames without flies (rows of NaN made by
    annotate_nan_frames) compare as they did. The tests of unisex_qc, per frame (= group of rows of one chunk and
    frame_number):
        yolov7: no row has modified != 0; all_found: number_of_animals rows;
        all_id_expected: the local identities, sorted, are 1..number_of_animals (0 with one animal);
        first / last_frame_idx: not the first / last frame of a chunk;
        inter: every fragment of the frame is among the fragments of the frame before it (the first frame passes);
        qc: yolov7 and all_found and inter and (first_frame_idx or all_id_expected), the same term twice as there.
    df is not changed.
    """
    if number_of_animals > 62:
        return analyze_experiment(df.copy(), number_of_animals=number_of_animals, chunksize=chunksize)
    chunk=df["chunk"].values
    frame_numbers=df["frame_number"].values
    if len(df) > 1 and not ((chunk[1:] > chunk[:-1]) | ((chunk[1:]==chunk[:-1]) & (frame_numbers[1:] >= frame_numbers[:-1]))).all():
        df=df.sort_values(["chunk", "frame_number"])
    values=df[QC_FEATURES].values.astype(np.int32)
    n_rows=values.shape[0]
    if n_rows==0:
        return pd.DataFrame({column: [] for column in QC_COLUMNS})

    keys=values[:, [QC_FEATURES.index("chunk"), QC_FEATURES.index("frame_number")]]
    new_frame=np.ones(n_rows, dtype=bool)
    new_frame[1:]=(keys[1:]!=keys[:-1]).any(axis=1)
    starts=np.flatnonzero(new_frame)
    frame_index=np.cumsum(new_frame)-1
    rows_per_frame=np.diff(np.append(starts, n_rows))

    local_identity=values[:, INDICES["identity"]].astype(np.int64)
    fragment=values[:, INDICES["fragment"]].astype(np.int64)
    frame_number=values[starts, INDICES["frame_number"]]

    yolov7_pass=np.logical_and.reduceat(values[:, INDICES["modified"]]==0, starts)
    all_found_pass=rows_per_frame==number_of_animals
    if number_of_animals > 1:
        # sorted == [1..N]: N rows, all in 1..N, all different (their bits make 2**N - 1)
        in_range=(local_identity >= 1) & (local_identity <= number_of_animals)
        bits=np.where(in_range, np.left_shift(1, np.clip(local_identity-1, 0, 62)), 0)
        all_id_expected_pass=all_found_pass & np.logical_and.reduceat(in_range, starts) \
            & (np.bitwise_or.reduceat(bits, starts)==(1 << number_of_animals)-1)
    else:
        all_id_expected_pass=all_found_pass & np.logical_and.reduceat(local_identity==0, starts)
    first_frame_idx_pass=frame_number % chunksize != 0
    last_frame_idx_pass=frame_number % chunksize != (chunksize-1)

    # inter: is (frame k, fragment f) among the (frame k-1, fragments of k-1)?
    key=(frame_index.astype(np.int64) << 32) | (fragment & 0xffffffff)
    key_before=((frame_index.astype(np.int64)+1) << 32) | (fragment & 0xffffffff)
    inter_qc_pass=np.logical_and.reduceat(np.isin(key, key_before), starts)
    inter_qc_pass[0]=True

    first_or_id=first_frame_idx_pass | all_id_expected_pass
    qc=yolov7_pass & all_found_pass & inter_qc_pass & first_or_id & first_or_id
    return pd.DataFrame({
        "frame_number": frame_number.astype(np.int64),
        "yolov7_qc": yolov7_pass,
        "all_found_qc": all_found_pass,
        "all_id_expected_qc": all_id_expected_pass,
        "first_frame_idx_qc": first_frame_idx_pass,
        "last_frame_idx_qc": last_frame_idx_pass,
        "inter_qc": inter_qc_pass,
        "qc": qc,
    })
