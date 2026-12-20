"""
Quantify difficulty of challenging frames

Run a QC that extracts behavioral features of the animals in a complex scene (requiring AI)
This helps users tell which scenes are very unlikely to have mistakes or are maybe likely
The features extracted are documented in scene_qc
"""

import os.path
import logging
import math
import glob


import yaml
from tqdm.auto import tqdm
import joblib
import numpy as np
import pandas as pd
import cupy as cp


from .qc import all_id_expected_qc
from flyhostel.data.human_validation.utils import load_tracking_data, frame_slices, use_loops
from flyhostel.data.interactions.neighbors_gpu import compute_distance_between_all_ids, find_closest_pair
from flyhostel.utils import (
    get_basedir,
    get_dbfile,
    get_chunksize,
    get_number_of_animals,
)

pd.set_option("display.max_rows", 1000)
logger=logging.getLogger(__name__)
logging.getLogger("flyhostel.data.interactions.neighbors_gpu").setLevel(logging.WARNING)


def all_id_expected_qc_scene(scene, number_of_animals):
    result=scene.groupby("frame_number").apply(lambda df: all_id_expected_qc(df[["id"]].values, number_of_animals=number_of_animals, idx=0)).all().item()
    return result


def scene_qc(scene, number_of_animals, chunksize):
    """
        Arguments:
            scene (pd.DataFrame): Dataset of animal positions (centroid_x and centroid_y)
              over time (frame_number) with identity annotation (id)
              and fragment annotation (fragment)
            number_of_animals (int)

        Returns:
            min_distance (float): Minimum distance observed between any two animals in the same frame
            gap_n_frames (int): Number of frames where the only broken fragment is broken.
                if infinite, more than 1 fragment is broken, if -1, the scene spans >2 chunks
            gap_distance (float): Pixels traveled by the animal in the frames where the only fragment is broken
                if infinite, more than 1 fragment is broken, if -1, the scene spans >2 chunks
            max_velocity (float): Maximum velocity observed by any animal between two consecutive frames
                if infinite, the number of animals in eacah frame does not match the expectation for at least one frame
            between_chunks (bool): If true, the scene spans >2 chunks
            broken (int): Whether all animals are found in all frames (0) or not (1)
            length (int): Number of frames making up the scene
            maintains_id (int): In scene where only 1 fragment is broken (giving 2 fragments),
                whether the 2 fragments have the same identity or not
            n_failed_fragments (int): Number of fragments that dont span the whole scene,
                which indicates they are broken due to some challenging behavior of the animal 
    """
    all_valid_ids=all_id_expected_qc_scene(scene, number_of_animals)
    min_distance, _=min_distance_between_animals_qc(scene)
    try:
        gap_n_frames, gap_distance, between_chunks, maintains_id, n_failed_fragments=fragment_gap_qc(scene, chunksize=chunksize)
    except Exception as error:
        logger.error(error)
        import ipdb; ipdb.set_trace()

    scene_length=len(scene["frame_number"].unique())
    # count how many times each id appears
    counts=scene.value_counts("id")
    try:
        # if all available ids appear in all frames
        if (counts==scene_length).all():
            broken=0
            try:
                max_velocity=max_velocity_qc_ideal(scene, number_of_animals)
            except ValueError:
                # this happens because the scene has length 1 and a velocity can therefore not be computed
                # Solution -> add one more frame to the scene?
                # For now just set max_velocity to high
                max_velocity=cp.inf

        else:
            broken=1
            max_velocity=max_velocity_qc_not_ideal(scene)
    except Exception as error:
        print(scene)
        raise error

 
    qc_pass=gap_n_frames==0 and gap_distance==0 and (between_chunks==0 or all_valid_ids==0)

    # qc.loc[~(
    #     (qc["gap_n_frames"]==0) & (qc["gap_distance"]==0)
    # )  & (
    #     (qc["between_chunks"]==0) | (qc["all_valid_ids"]==0)
    # )]
    

        
    return {
        "all_valid_ids": all_valid_ids,
        "min_distance": min_distance,
        "max_velocity": max_velocity,
        "gap_n_frames": gap_n_frames,
        "gap_distance": gap_distance,
        "maintains_id": maintains_id,
        "between_chunks": between_chunks,
        "broken": broken,
        "length": scene_length,
        "n_failed_fragments": n_failed_fragments,
        "pass": qc_pass,
    }

def min_distance_between_animals_qc(scene):
    if isinstance(scene, cp.ndarray):
        nx=cp
    else:
        nx=np

    scene["id_orig"]=scene["id"]
    scene["id"]=scene["in_frame_index"].copy().astype(str)
    ids=scene["id"].unique().tolist()
    if len(ids)==1:
        return nx.inf, (0, 0)
    else:
        distance_matrix=compute_distance_between_all_ids(scene, ids=ids, step=1)
        distance, (i, j) = find_closest_pair(distance_matrix, time_axis=2, partner_axis=1)
        i=i.tolist()
        j=j.tolist()
        # NOTE: what is k?
        k=int(nx.argmin(distance))
        if nx is np:
            min_distance=distance_matrix[k, i[k], j[k]].item()
        elif nx is cp:
            min_distance=distance_matrix[k, i[k], j[k]].get().item()

        focal_id=ids[k]
        other_ids=ids.copy()
        other_ids.pop(ids.index(focal_id))
        try:
            partner_id=other_ids[i[k]]
        except Exception as error:
            logger.error(error)
            import ipdb; ipdb.set_trace()

        return min_distance, (focal_id, partner_id)

def max_velocity_qc_ideal(scene, number_of_animals):
    """
    Return the maximum distance traveled by any animal
    between any pair of consecutive frames in the scene 
    """

    scene_length=len(scene["frame_number"].unique())
    coords=scene.sort_values(["frame_number", "id"])[["centroid_x", "centroid_y"]].values
    number_of_found_animals=len(scene["id"].unique())
    if number_of_animals!=number_of_found_animals:
        logger.warning("Number of animals found in scene starting in %s != %s", scene["frame_number"].iloc[0], number_of_animals)
        number_of_animals=number_of_found_animals

    try:
        coords=coords.reshape(scene_length, number_of_animals, -1)
    except Exception as error:
        logger.error("max_velocity_qc_ideal has failed processing scene starting in %s", scene["frame_number"].iloc[0])
        raise error
    distance=((cp.diff(coords, axis=0)**2).sum(axis=2)**0.5)
    return distance.max().get().item()

def max_velocity_qc_not_ideal(scene):
    coords_df=scene.sort_values(["frame_number", "id"])
    max_distance=0
    for id, coords in coords_df.groupby("id"):
        if coords.shape[0]==1:
            continue
        coords=coords[["centroid_x", "centroid_y"]].values
        distance=((cp.diff(coords, axis=0)**2).sum(axis=1)**0.5)
        
        max_distance=max(max_distance, distance.max().get().item())
    return max_distance


def fragment_gap_qc(scene, chunksize):

    chunks=scene["frame_number"]//chunksize
    number_of_missing_frames=-1
    gap_distance=-1
    maintains_id=None
    between_chunks=None
    
    if len(chunks.unique())>1:
        between_chunks=1
        return number_of_missing_frames, gap_distance, between_chunks,maintains_id, None
    between_chunks=0

    fragments=scene["fragment"].unique()
    frame_numbers=scene["frame_number"].unique()
    scene_length=len(frame_numbers)
    
    fragment_qc=[]
    for fragment_identifier in fragments:
        df_fragment=scene.loc[scene["fragment"]==fragment_identifier]
        n_frames=df_fragment.shape[0]
        distance=(cp.stack([
            cp.diff(df_fragment["centroid_x"]),
            cp.diff(df_fragment["centroid_y"])
        ], axis=1)**2).sum(axis=1)**0.5
    
        fragment_qc.append((
            (scene_length==n_frames),
            distance
        ))
    
    failed_fragments=sorted([fragments[i] for i in range(len(fragments)) if not fragment_qc[i][0]])
    if len(failed_fragments)==2:
        first_fragment, last_fragment = failed_fragments
        if np.isnan(first_fragment):
            last_observed=scene.loc[scene["fragment"].isna()].iloc[-1]
        else:
            last_observed=scene.loc[scene["fragment"]==first_fragment].iloc[-1]

        if np.isnan(last_fragment):
            first_observed=scene.loc[scene["fragment"].isna()].iloc[0]
        else:
            first_observed=scene.loc[scene["fragment"]==last_fragment].iloc[0]

        number_of_missing_frames=int(first_observed["frame_number"]-last_observed["frame_number"])
        gap_distance=(((last_observed[["centroid_x", "centroid_y"]].values-first_observed[["centroid_x", "centroid_y"]].values)**2).sum()**0.5).item()
        maintains_id=int(last_observed["id"]==first_observed["id"])

        return number_of_missing_frames, gap_distance, between_chunks,maintains_id, 2
    elif len(failed_fragments) == 1:
        maintains_id=None
        number_of_missing_frames=-1
        gap_distance=-1
        return number_of_missing_frames, gap_distance, between_chunks,maintains_id, 1
    elif len(failed_fragments) == 0:
        maintains_id=True
        number_of_missing_frames=0
        gap_distance=0
        return number_of_missing_frames, gap_distance, between_chunks,maintains_id, 0
        
    else:
        maintains_id=False
        # logger.debug(f"scene - {scene['frame_number'].iloc[0]}: {len(failed_fragments)} broken fragments found")
        number_of_missing_frames=math.inf
        gap_distance=math.inf
        return number_of_missing_frames, gap_distance, between_chunks,maintains_id, len(failed_fragments)

def run_qc_of_scene(scene, scene_start, manifest, number_of_animals, chunksize):
    output_yaml = os.path.join(os.path.dirname(manifest), os.path.splitext(os.path.basename(manifest))[0] + "_qc.yaml")
    logging.getLogger("flyhostel.data.interactions.neighbors_gpu").setLevel(logging.WARNING)
    if os.path.exists(output_yaml):
        with open(output_yaml, "r") as handle:
            result=yaml.load(handle, yaml.SafeLoader)
            
    else:
        if use_loops():
            result=scene_qc(scene, number_of_animals, chunksize=chunksize)
        else:
            result=scene_qc_fast(scene, number_of_animals, chunksize=chunksize)
        result["scene_start"]=scene_start
        with open(output_yaml, "w") as handle:
            yaml.dump(result, handle, yaml.SafeDumper)

    return result


def run_qc_of_scene_batch(kwargs_all):
    out=[]
    for kwargs in kwargs_all:
        out.append(
            run_qc_of_scene(**kwargs)
        )
    qc=pd.DataFrame(out)
    return qc

def annotate_scene_quality(experiment, folder, n_jobs=-2, sample_size=None):
    """
    Entrypoint of auto-annotate-qc
    
    """

    number_of_animals=get_number_of_animals(experiment)
    chunksize = get_chunksize(experiment)

    tracking_data=load_tracking_data(
        experiment,
        folder=folder,
        min_frame_number=None,
        max_frame_number=None,
        n_jobs=1,
        cache=True
    )

    # (the scenes take their ids from local_identity: the column "id" of identities this made was not used)
    manifests=sorted(glob.glob(f"{folder}/movies/{experiment}*jsonl"))
    if sample_size is not None:
        manifests=manifests[:sample_size]

    todo=[]
    for manifest in tqdm(manifests):
        key=os.path.join(os.path.dirname(manifest), os.path.splitext(os.path.basename(manifest))[0])
        output_yaml = key + "_qc.yaml"
        if os.path.exists(output_yaml):
            continue

        row=pd.read_csv(key + ".csv")
        todo.append((manifest, int(row["frame_number"]), int(row["nframes"])))

    # frames scene_start .. scene_start+scene_length (one more than the scene's), as before
    slices=frame_slices(tracking_data, [start for _, start, _ in todo], [start+length for _, start, length in todo])
    columns=["local_identity", "frame_number", "x","y", "in_frame_index", "fragment"]
    kwargs=[]
    manifests_todo=[]
    for (manifest, scene_start, scene_length), scene in zip(todo, slices):
        scene=scene[columns].copy()
        scene.columns=["id", "frame_number", "centroid_x", "centroid_y", "in_frame_index", "fragment"]
        kwargs.append({"scene": scene, "scene_start": scene_start, "manifest": manifest, "number_of_animals": number_of_animals, "chunksize": chunksize})
        manifests_todo.append(manifest)

    if len(manifests_todo) > 0:

        batches=[]
        batch_size=50
        n_batches=len(manifests_todo)//batch_size + 1

        for j in range(n_batches):
            batch=kwargs[(j*batch_size):(j+1)*batch_size]
            if len(batch)>0:
                batches.append(
                    batch
                )

        qc=joblib.Parallel(n_jobs=n_jobs)(
            joblib.delayed(run_qc_of_scene_batch)(batch)
            for batch in batches
        )

        qc=pd.concat(qc, axis=0)
        qc.to_csv(os.path.join(folder, "scene_qc.csv"))


# ---------------------------------------------------------------------------------------------------------------
# scene_qc without a pandas merge per pair of flies (153 pairs a scene with 18) and the GPU calls on tiny arrays whose
# results were not used: same dict, same values. The 2,566 scenes of FlyHostel1_6X_2026-11-08: 30.0 s with scene_qc,
# 9.6 s with one pivot per scene for the distances instead of the merges, 1.9 s with scene_qc_fast
# ---------------------------------------------------------------------------------------------------------------

def all_id_expected_per_frame(frame_number, ids, number_of_animals):
    """all_id_expected_qc_scene: every frame holds exactly the local identities 1..N (0 with one animal)"""
    if len(frame_number)==0:
        return True
    order=np.argsort(frame_number, kind="stable")
    frame_number=frame_number[order]
    ids=ids[order]
    starts=np.flatnonzero(np.concatenate([[True], frame_number[1:]!=frame_number[:-1]]))
    rows=np.diff(np.append(starts, len(frame_number)))
    if number_of_animals > 1:
        if number_of_animals > 62:
            return bool(all(sorted(ids[a:b])==list(range(1, number_of_animals+1))
                            for a, b in zip(starts, np.append(starts[1:], len(ids)))))
        in_range=(ids >= 1) & (ids <= number_of_animals)
        bits=np.where(in_range, np.left_shift(1, np.clip(ids.astype(np.int64)-1, 0, 62)), 0)
        ok=(rows==number_of_animals) & np.logical_and.reduceat(in_range, starts) \
            & (np.bitwise_or.reduceat(bits, starts)==(1 << number_of_animals)-1)
    else:
        ok=(rows==1) & np.logical_and.reduceat(ids==0, starts)
    return bool(ok.all())


def min_distance_in_frames(frame_number, ids, x, y):
    """the distance of min_distance_between_animals_qc: the smallest distance between two different ids in one frame
    (the first row of an id in a frame counts); inf when there is one id or no two ids share a frame"""
    if len(set(ids.tolist()))==1:
        return np.inf
    df=pd.DataFrame({"frame_number": frame_number, "id": ids, "x": x, "y": y})
    df=df.loc[~df.duplicated(["frame_number", "id"], keep="first")].sort_values(["frame_number", "id"])
    frame_number=df["frame_number"].values
    xs=df["x"].values
    ys=df["y"].values
    best=np.inf
    starts=np.flatnonzero(np.concatenate([[True], frame_number[1:]!=frame_number[:-1]]))
    ends=np.append(starts[1:], len(frame_number))
    for start, end in zip(starts, ends):
        if end-start < 2:
            continue
        i, j=np.triu_indices(end-start, k=1)
        fx=xs[start:end]
        fy=ys[start:end]
        best=min(best, np.sqrt((fx[i]-fx[j])**2 + (fy[i]-fy[j])**2).min())
    return float(best)


def fragment_gap_qc_fast(scene, chunksize):
    """fragment_gap_qc without the distances per fragment it computed on the GPU and did not use"""
    chunks=scene["frame_number"]//chunksize
    if len(chunks.unique())>1:
        return -1, -1, 1, None, None
    between_chunks=0
    fragments=scene["fragment"].unique()
    scene_length=len(scene["frame_number"].unique())
    values=scene["fragment"].values
    # a fragment is complete when it is in every frame (NaN never is: scene["fragment"]==NaN matched no row)
    failed_fragments=sorted([fragment for fragment in fragments if scene_length!=int((values==fragment).sum())])
    if len(failed_fragments)==2:
        first_fragment, last_fragment = failed_fragments
        if np.isnan(first_fragment):
            last_observed=scene.loc[scene["fragment"].isna()].iloc[-1]
        else:
            last_observed=scene.loc[scene["fragment"]==first_fragment].iloc[-1]
        if np.isnan(last_fragment):
            first_observed=scene.loc[scene["fragment"].isna()].iloc[0]
        else:
            first_observed=scene.loc[scene["fragment"]==last_fragment].iloc[0]
        number_of_missing_frames=int(first_observed["frame_number"]-last_observed["frame_number"])
        gap_distance=(((last_observed[["centroid_x", "centroid_y"]].values-first_observed[["centroid_x", "centroid_y"]].values)**2).sum()**0.5).item()
        maintains_id=int(last_observed["id"]==first_observed["id"])
        return number_of_missing_frames, gap_distance, between_chunks, maintains_id, 2
    elif len(failed_fragments)==1:
        return -1, -1, between_chunks, None, 1
    elif len(failed_fragments)==0:
        return 0, 0, between_chunks, True, 0
    else:
        return math.inf, math.inf, between_chunks, False, len(failed_fragments)


def scene_qc_fast(scene, number_of_animals, chunksize):
    """scene_qc: the same dict, same values (the velocities still on the GPU: with numpy the last digit of
    max_velocity differs in 1 of 3 scenes)"""
    all_valid_ids=all_id_expected_per_frame(scene["frame_number"].values, scene["id"].values, number_of_animals)
    # as min_distance_between_animals_qc, which renames the animals by their in_frame_index for what follows
    scene["id_orig"]=scene["id"]
    scene["id"]=scene["in_frame_index"].copy().astype(str)
    min_distance=min_distance_in_frames(scene["frame_number"].values, scene["id"].values,
                                        scene["centroid_x"].values, scene["centroid_y"].values)
    gap_n_frames, gap_distance, between_chunks, maintains_id, n_failed_fragments=fragment_gap_qc_fast(scene, chunksize=chunksize)
    scene_length=len(scene["frame_number"].unique())
    counts=scene.value_counts("id")
    if (counts==scene_length).all():
        broken=0
        try:
            max_velocity=max_velocity_qc_ideal(scene, number_of_animals)
        except ValueError:
            max_velocity=cp.inf
    else:
        broken=1
        max_velocity=max_velocity_qc_not_ideal(scene)
    qc_pass=gap_n_frames==0 and gap_distance==0 and (between_chunks==0 or all_valid_ids==0)
    return {
        "all_valid_ids": all_valid_ids,
        "min_distance": min_distance,
        "max_velocity": max_velocity,
        "gap_n_frames": gap_n_frames,
        "gap_distance": gap_distance,
        "maintains_id": maintains_id,
        "between_chunks": between_chunks,
        "broken": broken,
        "length": scene_length,
        "n_failed_fragments": n_failed_fragments,
        "pass": qc_pass,
    }
