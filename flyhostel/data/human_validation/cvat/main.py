# cvat.main.py

from flyhostel import lab_paths
import time
import os.path
import traceback
import logging
import copy
import math
from joblib import Memory

import numpy as np
import cudf
import pandas as pd
import sqlite3
from flyhostel.utils.utils import (
    get_chunksize,
    get_dbfile,
    get_basedir,
    get_pixels_per_mm,
    get_number_of_animals,
    get_zt_from_chunk,
    safe_cudf,
)
from flyhostel.data.human_validation.cvat.cvat_integration import (
    get_tasks_for_project,
    get_project_id_from_name,
    get_annotations,
    get_task_mtime
)
from flyhostel.data.human_validation.cvat.cross_machine_human import cross_machine_human
from flyhostel.data.human_validation.cvat.validator_annotations import (
    load_validator_annotations, validator_mtime, validator_problem_report, load_fragment_labels, select_fragment_labels,
)
from flyhostel.data.human_validation.cvat.utils import load_machine_data, get_dbfile, assign_in_frame_indices
from flyhostel.data.human_validation.cvat.fragments import make_identity_singletons, make_identity_tracks
from flyhostel.data.human_validation.cvat.identity import annotate_identity
from flyhostel.data.human_validation.cvat.gap_fill import fill_short_gaps
from flyhostel.data.human_validation.cvat.sqlite3 import write_validated_identity, write_validated_roi0, write_validated_concatenation
from flyhostel.data.human_validation.cvat.report import make_report, jump_report, cvat_problem_report
from flyhostel.data.human_validation.cvat.validation_csv import apply_validation_csv_file
from flyhostel.data.human_validation.cvat import integration_checks
from flyhostel.data.human_validation.cvat.stages import stage
from .courtship import prepare_data_for_identity_annnotation_with_courtship
logger=logging.getLogger(__name__)

try:
    cudf.DataFrame({"x": [1]})
except:
    raise ImportError(f"cudf is broken. Maybe a compatibility problem between this version of cudf {cudf.__version__} and the CUDA driver version")

REDOWNLOAD_FROM_CVAT=True
MEMORY = Memory(lab_paths.JOBLIB_CACHE, verbose=0)


def select_frame_interval(data, frames_from_annotation, first_frame_number, last_frame_number):
    """
    Give a validation dataset, figure out what are the first and last frames that the user validated
    to finalize the interval selection
    """

    if frames_from_annotation:
        if first_frame_number is None or last_frame_number is None:
            print("Inferring frame numbers")
            first_frame_number=data["frame_number"].min()
            last_frame_number=data["frame_number"].max()

    elif not frames_from_annotation and (first_frame_number is None or last_frame_number is None):
        raise ValueError("Either pass a --fn-interval or --frames-from-annotation")

    if last_frame_number is not None and np.isinf(last_frame_number):
        last_frame_number=data["frame_number"].max()

    assert ~np.isnan(first_frame_number)
    assert ~np.isnan(last_frame_number)
    return first_frame_number, last_frame_number


@MEMORY.cache
def _load_data_cached(
    experiment,
    tasks,
    redownload=REDOWNLOAD_FROM_CVAT,
    number_of_rows=1,
    number_of_cols=1,
    frames_from_annotation=False,
    first_frame_number=None,
    last_frame_number=None,
    image_format="v1",
    mtime=0,
    source="cvat",
    folder=None,
):
    return load_data(
        experiment=experiment,
        tasks=tasks,
        redownload=redownload,
        number_of_rows=number_of_rows,
        number_of_cols=number_of_cols,
        frames_from_annotation=frames_from_annotation,
        first_frame_number=first_frame_number,
        last_frame_number=last_frame_number,
        image_format=image_format,
        mtime=mtime,
        source=source,
        folder=folder,
    )


def load_data_cached(*args, **kwargs):
    """
    Safe wrapper around the persistent cache.

    Prevents downstream mutation of cached objects.
    """
    return copy.deepcopy(
        _load_data_cached(*args, **kwargs)
    )


def load_data(
    experiment,
    tasks,
    redownload=REDOWNLOAD_FROM_CVAT,
    number_of_rows=1,
    number_of_cols=1,
    frames_from_annotation=False,
    first_frame_number=None,
    last_frame_number=None,
    image_format="v1",
    mtime=0,
    source="cvat",
    folder=None,
):
    """
    source: "cvat" (the tasks' annotations) or "validator" (boxes of idtrackerai-validator's Annotate tab,
    in <folder>/validator_annotations.db; tasks are ignored)
    """
    basedir=get_basedir(experiment)
    number_of_animals=get_number_of_animals(experiment)
    chunksize=get_chunksize(experiment)


    if source=="validator":
        annotations_df, contours, mtime=load_validator_annotations(experiment, basedir, folder)
    else:
        annotations_df, contours, mtime=get_annotations(
            experiment, basedir, tasks,
            redownload=redownload,
            number_of_rows=number_of_rows,
            number_of_cols=number_of_cols,
            image_format=image_format
        )
    annotations_df["chunk"]=annotations_df["frame_number"]//chunksize

    first_frame_number, last_frame_number=select_frame_interval(annotations_df, frames_from_annotation, first_frame_number, last_frame_number)

    first_chunk = first_frame_number // chunksize
    last_chunk = last_frame_number // chunksize

    # ZT is computed with the reference_hour stored in the experiment's metadata
    first_zt=get_zt_from_chunk(experiment, first_chunk)
    last_zt=get_zt_from_chunk(experiment, last_chunk)

    print(f"Selected first and last frame numbers: {first_frame_number} ({first_chunk}) ZT = {first_zt} - {last_frame_number} ({last_chunk}) ZT = {last_zt}")

    # load original predictions (machine made)
    logger.info("Load predictions from frame number %s to %s", first_frame_number, last_frame_number)
    where_statement=f"WHERE frame_number >= {first_frame_number}"
    if ~np.isinf(last_frame_number):
        where_statement+=f" AND frame_number < {last_frame_number}"

    if ~np.isinf(last_frame_number):
        # same rows, read in parallel
        identity_machine, roi_0_machine=load_machine_data(basedir, first_frame_number=first_frame_number, last_frame_number=last_frame_number)
    else:
        identity_machine, roi_0_machine=load_machine_data(basedir, where=where_statement)
    identity_annotations, roi0_annotations, roi_0_machine, _=cross_machine_human(
        basedir, identity_machine, roi_0_machine,
        annotations_df,
        contours, number_of_animals,
        first_frame_number=first_frame_number,
        last_frame_number=last_frame_number
    )

    return (identity_machine, roi_0_machine), (identity_annotations, roi0_annotations), annotations_df, (first_frame_number, last_frame_number)


def integrate_data(
        experiment,
        tasks,
        first_frame_number=None,
        last_frame_number=None,
        use_cache=False,
        **kwargs,
    ):

    if kwargs.get("source", "cvat")=="validator":
        mtime = validator_mtime(kwargs["folder"])
    else:
        mtime = max([get_task_mtime(task) for task in tasks])
    print(f"Last updated: {mtime.isoformat()}")


    chunksize=get_chunksize(experiment)
    if use_cache:
        (identity_machine, roi_0_machine), (identity_annotations, roi0_annotations), annotations_df, (first_frame_number, last_frame_number)=load_data_cached(
            experiment,
            tasks,
            first_frame_number=first_frame_number,
            last_frame_number=last_frame_number,
            mtime=mtime,
            **kwargs
        )

    else:
        (identity_machine, roi_0_machine), (identity_annotations, roi0_annotations), annotations_df, (first_frame_number, last_frame_number)=load_data(
            experiment,
            tasks,
            first_frame_number=first_frame_number,
            last_frame_number=last_frame_number,
            **kwargs
        )


    roi_0_machine=roi_0_machine[["frame_number", "in_frame_index", "x", "y", "fragment", "modified", "class_name"]]
    identity_machine=identity_machine[["frame_number", "in_frame_index", "local_identity"]]
    roi_0_machine["validated"]=False
    identity_machine["validated"]=False

    logger.info("Integrating human annotations...")
    identity_tracks=make_identity_tracks(identity_annotations, roi0_annotations, chunksize)
    identity_singletons=make_identity_singletons(identity_annotations, roi0_annotations, chunksize)
    identity_singletons["validated"]=2

    # Generate machine data
    # This is a dataset of data points that combine spatial and identity information purely made by the machine
    logger.debug("Merge identity and ROI machine data")
    machine_data=identity_machine.merge(
        roi_0_machine[["frame_number", "in_frame_index", "fragment", "x", "y", "modified", "class_name"]],
        on=["frame_number", "in_frame_index"]
    )
    
    max_machine_fn=machine_data["frame_number"].max()
    max_human_fn=annotations_df["frame_number"].max()


    if max_machine_fn < max_human_fn:
        logger.warning(
        """
        You have validations outside of the machine data range (%s < %s).
        Did you pass an erroneous fn-interval?
        """, max_machine_fn, max_human_fn
    )
    
    machine_data["chunk"]=machine_data["frame_number"]//chunksize
    machine_data["validated"]=0

    # Generate human data
    # This is a dataset of data points that combine spatial and identity information purely made by the human
    logger.debug("Merge identity and ROI human data")
    human_data=roi0_annotations[[
        "annotation_id", "frame_number", "x", "y", "fragment", "chunk"
    ]].merge(
        identity_annotations[[
            "annotation_id", "local_identity", "is_a_crossing"
        ]], on="annotation_id"
    ).drop("annotation_id", axis=1)
    human_data.loc[human_data["is_a_crossing"].isna(), "is_a_crossing"]=False

    human_data["validated"]=2

    # Propagate human-made identities through the fragment structure found by the machine 
    logger.debug("Propagate human-made identities through the fragment structure")
    identity_tracks.to_csv("identity_tracks.csv")
    fragment_identities=identity_tracks[["chunk", "fragment", "local_identity"]].drop_duplicates()
    # labels the validator gave whole fragments (swap completion, solver, decisions): below any box a person saved
    if kwargs.get("source", "cvat")=="validator":
        fragment_labels=load_fragment_labels(kwargs["folder"])
        if fragment_labels is not None:
            fragment_identities=pd.concat([
                fragment_identities,
                select_fragment_labels(
                    fragment_labels, identity_tracks, machine_data, get_number_of_animals(experiment),
                    folder=kwargs["folder"],
                ),
            ], axis=0, ignore_index=True)
    machine_data_with_identity_annotations=machine_data.drop(["validated", "local_identity"], axis=1).merge(
        fragment_identities,
        on=["chunk", "fragment"],
        how="inner"
    )
    machine_data_with_identity_annotations["validated"]=1

    # Combine the human data with the machine data whose ids have been modified
    # The rest of the machine data is not included here.
    # This is achieved thanks to the how='inner', which means fragments with no human-made identity assignments are excluded
    logger.debug("Combine human and machine data")
    cross=human_data.merge(machine_data_with_identity_annotations.drop(["validated", "chunk", "fragment", "x", "y"], axis=1), on=["frame_number", "local_identity"],  indicator=True, how="outer")
    cross.loc[cross["class_name"].isna(), "class_name"]="undefined"

    wo_in_frame_index=cross.loc[cross["_merge"]=="left_only"].drop("_merge", axis=1)
    wt_in_frame_index=cross.loc[cross["_merge"]!="left_only"].drop("_merge", axis=1)
    wt_in_frame_index=machine_data_with_identity_annotations.merge(wt_in_frame_index[["frame_number", "in_frame_index", "local_identity"]], on=["frame_number", "in_frame_index", "local_identity"], how="left")

    human_data_and_propagation_via_fragments=pd.concat([
        wo_in_frame_index,
        wt_in_frame_index
    ], axis=0).sort_values(["frame_number","local_identity", "validated"], ascending=[True, True, False]).reset_index(drop=True)

    # human_data_and_propagation_via_fragments=pd.concat([
    #     human_data,
    #     machine_data_with_identity_annotations
    # ], axis=0).sort_values(["frame_number","local_identity", "validated"], ascending=[True, True, False]).drop_duplicates(
    #     ["frame_number","local_identity", "validated"]
    # )

    # Add blobs that belong to hybrid fragments that are crossings at some point but also separate flies at some other point
    # this happens when YOLOv7 classifies as a single fly a group of >1 flies
    # Capture fragments generated with the FMB (Fragment Must Break) tag
    # (NEW-FRAGMENT fragments are also in the machine data, so they are not de novo)
    # These are fragments present in the human annotation but not in the machine data
    # because they are generated by splitting a machine fragment in two
    de_novo_fragments=identity_tracks.merge(
        machine_data[["chunk","fragment"]].drop_duplicates(),
        on=["chunk","fragment"],
        how="left",
        indicator=True
    )
    # keep identity tracks exclusive to the human
    de_novo_fragments=de_novo_fragments.loc[de_novo_fragments["_merge"]=="left_only"].drop("_merge", axis=1)
    # get spatial information of those tracks
    de_novo_fragments=de_novo_fragments.merge(
        roi0_annotations[["in_frame_index", "x", "y", "frame_number"]],
        on=["frame_number", "in_frame_index"],
        how="left"
    )

    de_novo_fragments["validated"]=2
    identity_singletons["modified"]=0
    identity_singletons["class_name"]="undefined"
    de_novo_fragments["modified"]=0
    de_novo_fragments["class_name"]="undefined"

    # Add blobs from crossing fragments (fragment set to na)
    annotations_without_clean_spatial_machine_data_and_rest_of_machine_data=pd.concat([
        identity_singletons[machine_data.columns],
        de_novo_fragments[machine_data.columns],
        machine_data,
    ], axis=0).reset_index(drop=True)

    index=annotations_without_clean_spatial_machine_data_and_rest_of_machine_data.duplicated([
        "frame_number", "local_identity"
    ])
    discarded=annotations_without_clean_spatial_machine_data_and_rest_of_machine_data.loc[index]
    discarded.to_csv("discarded_machine_data.csv")
    annotations_without_clean_spatial_machine_data_and_rest_of_machine_data=annotations_without_clean_spatial_machine_data_and_rest_of_machine_data.loc[~index]

    # First discard:
    # all duplicates come from data_not_corrected (machine annotation) with the same local identity as a human annotation
    # because the data is sorted by frame number and validated (True=human and False=machine)
    # so we will in any case keep the human annotation in lid_fragment_index_nofragm

    # PS The validated data comes first because the concat above has first the human data and then the machine data

    # TODO
    # Write test that verifies in experiment FlyHostel4_6X_2023-08-31_13-00-00  chunk 220 frame_idx 25181 (7090181) that the flies get local_identity 5 and 2
    # Also frame 10194436 from same experiment

    duplications=annotations_without_clean_spatial_machine_data_and_rest_of_machine_data[["chunk", "fragment"]].drop_duplicates().merge(
        human_data_and_propagation_via_fragments[["chunk", "fragment"]].drop_duplicates(), how="outer", indicator=True
    )

    annotations_without_clean_spatial_machine_data_and_rest_of_machine_data_clean=duplications.loc[duplications["_merge"]=="left_only"].merge(
        annotations_without_clean_spatial_machine_data_and_rest_of_machine_data,
        how="left",
        on=["chunk", "fragment"]
    )

    # combine all data sources
    updated_data=pd.concat([
        human_data_and_propagation_via_fragments,
        annotations_without_clean_spatial_machine_data_and_rest_of_machine_data_clean[machine_data_with_identity_annotations.columns]
    ], axis=0).sort_values(["frame_number", "validated"], ascending=[True, False])\
        .reset_index(drop=True)
        # .drop_duplicates(["frame_number", "fragment"])

    
    report_data={
        "identity_tracks": identity_tracks,
        "roi0_annotations": roi0_annotations,
        "identity_annotations": identity_annotations
    }

    return updated_data, machine_data, report_data, (first_frame_number, last_frame_number)



def manual_validations(experiment, updated_data, machine_data, first_frame_number, last_frame_number, folder, source="cvat", **report_data):

    number_of_animals=get_number_of_animals(experiment)
    chunksize=get_chunksize(experiment)

    # flies_lid_0=list_flies_with_lid_0(new_data)
    # flies_lid_0.to_csv(os.path.join(folder, "flies_lid_0.csv"))

    # roi_0_table.loc[~roi_0_table["class_name"].isna()]
    # Annotate whether the prediction is made by YOLOv7 or pixel segmentation, and if it is, then what YOLOv7 class it has
    #out=new_data.merge(roi_0_machine[["in_frame_index", "frame_number", "class_name"]], on=["frame_number", "in_frame_index"], how="left")

    # Finally, integrate the manually made validations contained in validation.csv

    logger.debug("Integrate manual annotations from validation.csv")
    validation_csv=f"{folder}/validation.csv"
    if os.path.exists(validation_csv):
        new_data=apply_validation_csv_file(updated_data.copy(), machine_data, validation_csv, chunksize, replace=True)
    else:
        new_data=updated_data.copy()

    new_data.drop_duplicates(["frame_number", "local_identity"], inplace=True)
    out_file=os.path.join(folder, f"{experiment}_without_validation_csv.feather")
    new_data.reset_index(drop=True).to_feather(out_file)

    if os.path.exists(validation_csv):
        new_data=apply_validation_csv_file(new_data.copy(), machine_data, validation_csv, chunksize, replace=False)


    # TODO not needed in theory?
    new_data.drop_duplicates(["frame_number", "local_identity"], inplace=True)

    # Second discard:
    # Discard remaining predictions with local identity of 0 in frames where a human validation is also present
    # This means such predictions were ignored by the human (because they are wrong)
    logger.debug("Removing bad machine predictions")
    validated_frames=new_data.groupby("frame_number").agg({"validated": np.sum}).reset_index()
    validated_frames=validated_frames.loc[validated_frames["validated"]>0]
    new_data["frame_validated"]=False
    new_data.loc[new_data["frame_number"].isin(validated_frames["frame_number"]), "frame_validated"]=True
    new_data=new_data.loc[~((new_data["local_identity"]==0) & (new_data["frame_validated"]==True))]

    # TODO Remove this line unless proven we need it
    # new_data.drop_duplicates(["frame_number", "fragment"], inplace=True, keep="last")

    # remove animals with local identity 0 where the frame has been validated
    # this makes sense becomes since it's been validated, all flies with local identity 0 either are ignored
    # or acquired a positive local identity

    logger.debug("Assign in frame index")
    test_duplicated_blobs(new_data, chunksize)
    new_data=assign_in_frame_indices(new_data, number_of_animals, experiment=experiment)

    logger.debug("Assing in_frame_index")
    new_data.sort_values("frame_number", inplace=True)
    new_data["frame_idx"]=new_data["frame_number"]%chunksize
    new_data=assign_in_frame_indices(new_data, number_of_animals, experiment=experiment)

    make_report(folder, new_data=new_data, number_of_animals=number_of_animals, chunksize=chunksize, experiment=experiment,
                source=source, **report_data)

    if first_frame_number is not None:
        new_data=new_data.loc[(new_data["frame_number"]>=first_frame_number)]
    if last_frame_number is not None:
        new_data=new_data.loc[(new_data["frame_number"]<=last_frame_number)]
        

    return new_data


def local_identity_as_int(local_identity):
    """
    Same as [np.nan if np.isnan(x) else int(x) for x in local_identity] (int64, or float64 if any is missing),
    without a loop in Python
    """
    if local_identity.shape[0]==0 or local_identity.dtype.kind not in "iuf":
        return [np.nan if np.isnan(x) else int(x) for x in local_identity]
    values=local_identity.values
    if local_identity.dtype.kind=="f":
        missing=np.isnan(values)
        if missing.any():
            # int(x) truncates towards 0, as np.trunc
            return np.where(missing, np.nan, np.trunc(values)).astype(np.float64)
    return values.astype(np.int64)


def read_annotated_table(path, first_frame_number, last_frame_number, chunksize):
    if os.path.exists(path):
        annotated_table=pd.read_csv(path)
        if "chunk_after" not in annotated_table:
            annotated_table["chunk_after"]=annotated_table["chunk"]+1
            
        annotated_table=annotated_table.loc[
            (annotated_table["chunk"]>=first_frame_number//chunksize) &
            (annotated_table["chunk"]<=last_frame_number//chunksize)
        ]
        if annotated_table.shape[0]==0:
            logger.warning("Ignoring annotated table!")
            annotated_table=None
    else:
        annotated_table=None
    
    return annotated_table

def integrate_human_annotations(
        experiment,
        folder,
        first_frame_number=None,
        last_frame_number=None,
        tasks=None,
        multisex = False,
        redownload=REDOWNLOAD_FROM_CVAT,
        source="cvat",
        **kwargs
    ):
    """
    Add human validated identity tracks to a flyhostel dbfile
    Annotations are downloaded from a locally running CVAT instance and stored in the form of new tables in the dbfile

    This function returns None. Its purpose is to add or regenerate 3 tables in the dbfile of the experiment:
        IDENTITY_VAL: Same information as IDENTITY, but containing human annotations
        ROI_0_VAL: Same information as ROI_0, but containing human annotations
        CONCATENATION_VAL: Same information as CONCATENATION, but containing human annotations

    The identity information is organized in tracks and singletons:

       * An identity track consists of a pair of a fragment identifier and a chunk.
           The track informs which local identity acquired all blobs within an idtrackerai fragment and within the same chunk
           The track has the ability that it can propagate the identity given by a human to one blob in the fragment
               to all other blobs in the same fragment
        * An identity singleton consists of an identity assigned to a blob which has no fragment or it's a crossing
            blobs without fragments are generated when the human marks a fly _de_ _novo_ i.e. idtrackerai did not segment it as a separate fly because
                1) it is missed
                2) it is segmented merged with another fly but the merged blob is not marked as a crossing (even though it is)
            crossings occur when the crossing detector of idtrackerai marks a blob as a crossing

    Throughout the code the terms machine data and human data are used:

        machine_data refers to identity assigments and segmentations produced by the machine, either AI or not (stored in a SQLite file)
        human_data or annotations refers to the identity assignemtns and segmentations produced by a human (stored in a CVAT task)

    A data point (combination of spatial and identity information) can have a value in the field "validated" out of 3 levels

    2: The data point itself is modified by a human
    1: The data point is not modified by a human directly, but some other data point in its fragment is modified by a human
    0: The data point is not modified at all (still may be validated by the human, just not modified) 


    Arguments
        * experiment (str): Identifier of the flyhostel run (FlyHostelX_YX_YYYY-MM-DD_HH-MM-SS)
        * folder (str): Where to save output csv files
        * tasks (list): Task IDs corresponding to this experiment
        * first_frame_number (int): First frame number of the validation tables
        * last_frame_number (int): Last frame number of the validation tables
        * source (str): "cvat" (annotations of the CVAT tasks) or "validator" (boxes saved in idtrackerai-validator's
            Annotate tab, <folder>/validator_annotations.db; tasks are not used)
    """

    if multisex:
        image_format="v2"
        images_subfolder="images_intervals"
    else:
        image_format="v1"
        images_subfolder=None


    if source=="validator":
        tasks=()
    elif tasks is None:
        tasks=get_tasks_for_project(get_project_id_from_name(experiment))
    number_of_animals=get_number_of_animals(experiment)
    chunksize=get_chunksize(experiment)

    updated_data, machine_data, report_data, (first_frame_number, last_frame_number)=integrate_data(
        experiment, tasks=tasks,
        first_frame_number=first_frame_number,
        last_frame_number=last_frame_number,
        image_format=image_format,
        redownload=redownload,
        source=source,
        folder=folder,
        **kwargs
    )

    assert first_frame_number is not None
    assert last_frame_number is not None
        
    
    stage("Applying the human annotations to the tracking")
    new_data=manual_validations(experiment, updated_data, machine_data, first_frame_number=first_frame_number, last_frame_number=last_frame_number, **report_data, folder=folder, source=source)

    # required when a fly does not overlap between 2 chunks due to a lag to high between chunks
    annotated_table_file=os.path.join(folder, "validation_lags.csv")
    annotated_table=read_annotated_table(annotated_table_file, first_frame_number, last_frame_number, chunksize)
    stage("Writing the merged table")
    new_data.to_feather(f"{folder}/new_data.feather")

    try:
        out_file=os.path.join(folder, f"{experiment}_without_identity.feather")

        logger.debug("Annotate identity")
        logger.debug(f"Saving data until annotate_identity to {out_file}")
        new_data.loc[~new_data["local_identity"].isna(), "local_identity"]=new_data.loc[~new_data["local_identity"].isna(), "local_identity"].astype(int)
        
        new_data.reset_index(drop=True).to_feather(out_file)

        new_data["local_identity"]=local_identity_as_int(new_data["local_identity"])
        new_data["is_a_crossing"]=new_data["is_a_crossing"].astype(bool)

        new_data = new_data.loc[~new_data["local_identity"].isna()]
        new_data["fragment"]=new_data["fragment"].astype(np.float64)
    
        if multisex:
            new_data, all_intervals_ok_labels, all_intervals_engaged_labels = \
                prepare_data_for_identity_annnotation_with_courtship(
                    experiment, new_data,
                )
        else:
            all_intervals_ok_labels = {}
            all_intervals_engaged_labels = {}



        # cudf refuses object columns holding numbers (e.g. ints stored as object)
        stage("Propagating identities across chunks")
        new_data = new_data.infer_objects()
        safe_cudf(new_data)
        new_data_cudf = cudf.DataFrame(new_data)

        out = annotate_identity(
            new_data_cudf,
            number_of_animals,
            chunksize,
            annotated_table=annotated_table,
            all_intervals_ok_labels=all_intervals_ok_labels,
            all_intervals_engaged_labels=all_intervals_engaged_labels,
            verbose=False,
        )

        if "synthetic_courtship" in out.columns:
            courting = out.loc[out["synthetic_courtship"].fillna(False).astype(bool)]
            if courting["in_frame_index"].isna().any():
                raise ValueError("Courtship rows without in_frame_index:\n"
                                f"{courting.loc[courting['in_frame_index'].isna()].head()}")
            per_frame = courting.groupby(["interval_id", "frame_number"])["identity"].nunique()
            short = per_frame[per_frame < 2]
            if len(short):
                raise ValueError(
                    f"{len(short)} courtship frame(s) with fewer than 2 identities, e.g.\n"
                    f"{short.head(10)}"
                )
                
    except Exception as error:
        raise error

    # 1-3 frame gaps of a fly between two of its rows: interpolated (validated=3), counted, not problems
    stage("Filling short identity gaps")
    out, _ = fill_short_gaps(out, number_of_animals, chunksize, folder=folder)

    # Save result!
    stage("Writing integrated table")
    out_file=os.path.join(folder, f"{experiment}.feather")
    logger.debug("Saving ---> %s", out_file)
    out.reset_index(drop=True).to_feather(out_file)

    # reports
    pixels_per_mm=get_pixels_per_mm(experiment)
    stage("Building report (jumps, missing tracks)")
    jump_report(out, folder, number_of_animals, chunksize, pixels_per_mm=pixels_per_mm, images_subfolder=images_subfolder)
    stage("Building report (frames still with problems)")
    if source=="validator":
        validator_problem_report(out, folder, number_of_animals, pixels_per_mm=pixels_per_mm,
                                 experiment=experiment, chunksize=chunksize)
    else:
        cvat_problem_report(out, folder, experiment, number_of_animals, chunksize, pixels_per_mm=pixels_per_mm)
    df_identity=out[["frame_number", "in_frame_index", "local_identity", "identity", "validated"]].reset_index(drop=True)

    stage("Building report (first / last frame seen)")
    groupby=df_identity.groupby("local_identity")
    logger.debug("Number of frames seen\n%s", groupby.size())
    first_seen=groupby.first()
    last_seen=groupby.last()

    logger.debug("First frame seen\n%s", first_seen)
    logger.debug("Last frame seen\n%s", last_seen)
    first_seen.to_csv(f"{experiment}_first_seen.csv")
    last_seen.to_csv(f"{experiment}_last_seen.csv")

    if df_identity["identity"].isna().any():
        logger.error("NaN identities:")
        nan_rows=df_identity["identity"].isna()
        logger.error(df_identity.loc[nan_rows])
        df_identity=df_identity.loc[~nan_rows]

    df_identity["identity"]=df_identity["identity"].astype(np.int32)
    df_identity["local_identity"]=df_identity["local_identity"].astype(np.int32)

    df_roi0=out[["frame_number", "in_frame_index", "x", "y", "fragment", "modified", "class_name", "validated"]].reset_index(drop=True)
    df_roi0["chunk"]=df_roi0["frame_number"]//chunksize
    df_roi0["frame_idx"]=df_roi0["frame_number"]%chunksize

    counts=df_roi0.groupby(["frame_number", "in_frame_index"]).size().reset_index(name="count")
    mistakes=counts.loc[counts["count"]>1]
    mistakes=mistakes.groupby("frame_number").first().reset_index()

    if mistakes.shape[0]==0:
        pass
    else:
        mistakes.to_csv(os.path.join(folder, "in_frame_index_mistakes.csv"))
        raise ValueError(f"""
                         Mistakes:
                         {mistakes}
                         """)

    df_concatenation=df_identity[["frame_number", "local_identity", "identity"]].copy()
    df_concatenation["chunk"]=df_concatenation["frame_number"]//chunksize
    df_concatenation=df_concatenation.groupby(["chunk", "identity", "local_identity"]).first().reset_index()[["chunk", "identity", "local_identity"]]

    stage("Writing validated tables (feathers)")
    # the checks below are kept for save-human-annotations only when made from the feathers written now
    integration_checks.forget(folder)
    for name, df in [("IDENTITY_VAL", df_identity), ("ROI_0_VAL", df_roi0), ("CONCATENATION_VAL", df_concatenation)]:
        path=os.path.join(folder, f"{name}.feather")
        logger.debug("Saving --> %s", path)
        df.reset_index(drop=True).to_feather(path)

    # one identity per fragment (save-human-annotations refuses to write the tables if it fails)
    # and every fly in every frame (warning)
    stage("Writing checks")
    dbfile=get_dbfile(get_basedir(experiment))
    stamp=integration_checks.source_stamp(folder, dbfile)
    checks=integration_checks.run_checks(
        df_identity, df_roi0, number_of_animals, chunksize,
        dbfile=dbfile, label="integrate-human-annotations",
    )
    integration_checks.report(checks, folder)
    # save-human-annotations reuses them while the feathers and the dbfile stay as they are now
    if stamp is not None and stamp==integration_checks.source_stamp(folder, dbfile):
        integration_checks.remember(
            checks, folder, stamp,
            integration_checks.checks_key(df_identity, df_roi0, number_of_animals, chunksize),
        )
    if not checks["ok"]:
        logger.error("The integrated tables have fragments with more than one local identity: "
                     "save-human-annotations will refuse to write them (see %s)",
                     os.path.join(folder, integration_checks.CHECKS_FILES["summary"]))

    groupby=df_identity.groupby("identity")
    print("Number of frames seen")
    print(groupby.size())
    print("First frame seen")
    print(groupby.first())
    print("Last frame seen")
    print(groupby.last())


def save_human_annotations(experiment, folder, first_frame_number=None, last_frame_number=None, frames_from_annotation=False,
                           allow_fragment_identity_conflicts=False):
    """
    Write the integrated tables (IDENTITY_VAL, ROI_0_VAL, CONCATENATION_VAL feathers in folder) to the dbfile.
    The tables are checked first (integration_checks): nothing is written when a fragment carries more than one
    local identity (FragmentIdentityError), unless allow_fragment_identity_conflicts.
    Frames with fewer flies than the experiment's are only reported.
    """

    basedir=get_basedir(experiment)
    dbfile=get_dbfile(basedir)


    # integrate-human-annotations' checks are reused when these files are as it left them
    stamp=integration_checks.source_stamp(folder, dbfile)
    dfs={}
    for name in ["IDENTITY_VAL", "ROI_0_VAL", "CONCATENATION_VAL"]:
        dfs[name]=pd.read_feather(
            os.path.join(
                folder, f"{name}.feather"
            )
        )
        if "frame_number" in dfs[name].columns:
            first_frame_number, last_frame_number=select_frame_interval(dfs[name], frames_from_annotation, first_frame_number, last_frame_number)

            dfs[name]=dfs[name].loc[
                (dfs[name]["frame_number"]>=first_frame_number) & (dfs[name]["frame_number"]<=last_frame_number)
            ]

    number_of_animals=get_number_of_animals(experiment)
    chunksize=get_chunksize(experiment)
    key=integration_checks.checks_key(dfs["IDENTITY_VAL"], dfs["ROI_0_VAL"], number_of_animals, chunksize)
    checks=None
    if stamp is not None and stamp==integration_checks.source_stamp(folder, dbfile):
        checks=integration_checks.recall(folder, stamp, key, label="save-human-annotations")
    if checks is None:
        checks=integration_checks.run_checks(
            dfs["IDENTITY_VAL"], dfs["ROI_0_VAL"], number_of_animals, chunksize,
            dbfile=dbfile, label="save-human-annotations",
        )
    else:
        logger.info("Integration checks: those of integrate-human-annotations on the same feathers")
    integration_checks.report(checks, folder)
    integration_checks.raise_if_conflicts(checks, allow=allow_fragment_identity_conflicts)
    stage("Writing validated tables to the database")

    write_validated_roi0(dfs["ROI_0_VAL"], dbfile)
    write_validated_identity(dfs["IDENTITY_VAL"], dbfile)
    write_validated_concatenation(dfs["CONCATENATION_VAL"], dbfile)
    with sqlite3.connect(dbfile) as conn:
        cursor=conn.cursor()
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_store_index_time_frame ON STORE_INDEX (frame_time, frame_number);")



def list_flies_with_lid_0(data):
    missing_identity=data.loc[data["local_identity"]==0][["chunk", "fragment"]].drop_duplicates()
    out=[]
    for i, row in missing_identity.iterrows():
        out.append(data.loc[
            (data["chunk"]==row["chunk"]) & (data["fragment"]==row["fragment"])
        ])
    if out:
        out=pd.concat(out, axis=0)
    else:
        out=pd.DataFrame({"chunk": [], "fragment": []})
    return out




def test_duplicated_blobs(data, chunksize):
    df=data.loc[data["frame_number"]%chunksize==0]
    df_duplicated=df.loc[df.duplicated(["chunk", "x"])]
    if df_duplicated.shape[0]>0:
        logger.error("Duplicated blobs")
        logger.error(df_duplicated)
        # raise ValueError

