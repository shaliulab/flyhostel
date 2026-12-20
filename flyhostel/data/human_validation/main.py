"""
Generate short videos whenever the tracking analysis captured in the dbfile
has issues
"""
import os.path
import logging
import joblib
from tqdm.auto import tqdm
from flyhostel.utils.utils import (
    get_framerate,
    get_basedir,
    get_first_frame,
    get_last_frame,
    get_number_of_animals,
    get_dbfile,
    get_chunksize,
)
from flyhostel.data.human_validation.utils import load_tracking_data, FIELD, frame_slices, use_loops
from flyhostel.data.human_validation.qc import analyze_experiment, analyze_experiment_vectorized
from flyhostel.data.human_validation.video import generate_validation_video, write_scene_without_video, recording_frames
from flyhostel.data.pose.ethogram.utils import annotate_bouts, annotate_bout_duration

logger=logging.getLogger(__name__)

TESTING=False


def annotate_for_validation(
        experiment,
        output_folder,
        format,
        time_window_length=1,
        n_jobs=20,
        min_frame_number=None,
        max_frame_number=None,
        cache=False,
        videos=True,
    ):
    """
    Generate movies capturing each scene where validation may be needed based on heuristics and QC
    It is the entrypoint of make-identogram

    videos=False (make-identogram --no-videos): each scene gets its csv and manifest, what auto-annotate-qc and
    the validator app read, but no video (export-images, which makes CVAT's images, needs them). Scenes whose
    frame count cannot be told from the recording's index are still made with their video.

    QC is performed in analyze_experiment
    Then frames with some QC problem are saved as videos,
        one video for every group of consecutive frames with problems
    """


    basedir=get_basedir(experiment)
    number_of_animals=get_number_of_animals(experiment)
    dbfile=get_dbfile(basedir)
    chunksize = get_chunksize(experiment)
    framerate = get_framerate(experiment)

    output_path_csv=os.path.join(output_folder, experiment + f"_machine-qc-index-{time_window_length}-s.csv")

    df=None
    qc_fail=None

    if min_frame_number is None:
        min_frame_number=get_first_frame(dbfile)

    if max_frame_number is None:
        max_frame_number=get_last_frame(dbfile)

    print(f"Analyzing from frame {min_frame_number} ({min_frame_number//chunksize}) to {max_frame_number} ({max_frame_number//chunksize})")

    
    df=load_tracking_data(
        experiment, output_folder,
        min_frame_number=min_frame_number,
        max_frame_number=max_frame_number,
        n_jobs=n_jobs, cache=cache
    )
    df["t_round"]=df["t"].copy()

    logger.debug("Running QC of experiment %s", experiment)

    if use_loops():
        qc=analyze_experiment(
            df.copy(),
            number_of_animals=number_of_animals,
            chunksize=chunksize,
            n_jobs=n_jobs,
        )
    else:
        qc=analyze_experiment_vectorized(df, number_of_animals=number_of_animals, chunksize=chunksize)
    qcs=[col for col in qc.columns if col != "frame_number"]
    qc["chunk"]=qc["frame_number"]//chunksize

    logger.info("%s %% of %s passes QC", round(100*qc["qc"].mean(), 2), experiment)

    qc_rle = annotate_bout_duration(annotate_bouts(qc.copy(), variable="qc"), fps=framerate)\
        .query("bout_in==1")\
        .rename({"bout_out": "length", "qc": "status"}, axis=1)

    qc_fail=qc_rle.loc[qc_rle["status"]==False].copy()

    margin_size=2
    qc_fail["last_frame_number"]=qc_fail["frame_number"]+qc_fail["length"]+margin_size
    qc_fail["frame_number"]-=margin_size
    qc_fail.to_csv(output_path_csv)

    data=[]
    slices=frame_slices(df, qc_fail["frame_number"].values, qc_fail["last_frame_number"].values)
    for (i, qc_result), tracking_data in zip(qc_fail.iterrows(), slices):
        if df.shape[0]>0:
            data.append({"qc_result": qc_result, "tracking_data": tracking_data})

    logger.debug("Will generate %s videos", len(data))

    if TESTING:
        data=data[:3]

    movies_folder=os.path.join(output_folder, "movies")
    os.makedirs(movies_folder, exist_ok=True)
    
    # these could be fetched inside generate_validation_video
    # but we save lots of lookups to the dbfile this way
    kwargs=dict(chunksize=chunksize, framerate=framerate, number_of_animals=number_of_animals)
    if not videos:
        recorded=recording_frames(experiment)
        with_video=[
            d for d in tqdm(data)
            if not write_scene_without_video(experiment, d["qc_result"], movies_folder, recorded, chunksize, format=format)
        ]
        logger.info("%s scenes without video, %s with", len(data)-len(with_video), len(with_video))
        data=with_video
    joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(
            generate_validation_video
        )(
            experiment,
            **d,
            output_folder=movies_folder,
            format=format,
            field=FIELD,
            **kwargs
        )
        for d in tqdm(data)
    )
    return df, qc_fail


def bin_windows(df, time_window_length=1):
    """
    Bin the tracking results into brief bins. Every unique entry of local identity identity chunk fragment or modified
    gets a separate bin
    """
    df["t_round"]=time_window_length*(df["t"]//time_window_length)
    # df["t_round"]=df["t"].copy()

    df_bin=df.drop_duplicates(["t_round","local_identity", "identity", "chunk", "fragment", "modified"])[[
        "t_round","local_identity", "identity", "chunk", "fragment", "modified", "x", "y"
    ]]

    df_bin=df_bin.merge(
        df[["t_round", "frame_number", "chunk", "frame_idx"]].groupby(["t_round", "chunk"]).first().reset_index(),
        on=["t_round", "chunk"],
        how="left"
    )
    df_bin.sort_values(["chunk", "frame_number", "local_identity"], inplace=True)
    return df_bin
