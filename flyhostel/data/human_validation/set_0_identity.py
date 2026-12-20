import os.path
import yaml
import joblib
from tqdm.auto import tqdm
import numpy as np
import pandas as pd
import logging
logger=logging.getLogger(__name__)

# Update local_identity
def set_0_identity_to_negative(df, field="identity", n_jobs=1):
    """
    Replaces all instances of local identity = 0 by 
    negative local identities so that no two flies have the same local identity=0
    """

    frame_number_with_missing_flies=df.loc[df["local_identity"]==0, "frame_number"].unique()
    shape=df.shape

    df_ok=df.loc[~df["frame_number"].isin(frame_number_with_missing_flies)].copy()
    df_not_ok=df.loc[df["frame_number"].isin(frame_number_with_missing_flies)].copy()
    del df

    if df_not_ok.shape[0] > 0:
        df_not_ok.sort_values(["frame_number", "fragment"], inplace=True)
        diff=np.diff(df_not_ok["frame_number"])
        new_scene=np.concatenate([
            [True],
            diff>1
        ])
        df_not_ok["scene"]=np.cumsum(new_scene)

        dfs=set_0_identity_to_negative_in_all_scenes(df_not_ok, n_jobs=n_jobs, field=field)

        df_not_ok=pd.concat(dfs, axis=0)
        df=pd.concat([
            df_ok,
            df_not_ok
        ], axis=0)
    else:
        df=df_ok

    df.sort_values(["frame_number", "fragment"], inplace=True)

    assert shape[0]==df.shape[0], f"{shape[0]}!={df.shape[0]}"

    return df


def set_0_identity_to_negative_in_all_scenes(df, n_jobs, field="identity"):
    dfs=joblib.Parallel(
        n_jobs=n_jobs
    )(
        joblib.delayed(
            set_0_identity_to_negative_in_scene
        )(
            df_scene.copy(), field=field, scene_id=scene_id
        )
        for scene_id, df_scene in df.groupby("scene")
    )
    return dfs


def set_0_identity_to_negative_in_scene(df, field="identity", scene_id=None):

    # Track the last used identity for animals with identity == 0
    counter = 0
    # Dictionary to store the fragment and its updated identity
    fragment_identity = {}

    out_df=df.copy()

    for index, row in tqdm(df.iterrows()):

        fragment_identifier=row['fragment'].item()
        if row[field] == 0:
            if fragment_identifier in fragment_identity:
                # If fragment already encountered, use the stored identity
                out_df.at[index, field] = fragment_identity[fragment_identifier]
            else:
                # Assign new identity and update the counter and dictionary
                counter-=1
                out_df.at[index, field] = counter
                fragment_identity[fragment_identifier] = counter

    if scene_id is not None:
        logfile=os.path.join(
            "logs",
            str(scene_id).zfill(6) + "_" + str(df["frame_number"].iloc[0]) + "_status.txt"
        )

        metadata={
            "scene_size": df.shape[0],
            "min_counter": counter,
            "fragment_identity": fragment_identity
        }
        logger.debug(metadata)
        with open(logfile, "w") as handle:
            yaml.dump(metadata, handle, yaml.SafeDumper)

    return out_df


def _negative_ids(scene, fragment, values):
    """values (field of the rows whose field is 0, in table order) replaced as the loop of
    set_0_identity_to_negative_in_scene does: in each scene, -1, -2, ... per fragment in the order the fragments first
    appear; a row without fragment (NaN) always gets a new number (the loop's dict never finds a NaN again)"""
    z=pd.DataFrame({"scene": scene, "fragment": fragment, "pos": np.arange(len(scene))})
    nan=z["fragment"].isna().values
    first=z["pos"].values.copy()
    first[~nan]=z.loc[~nan].groupby(["scene", "fragment"], sort=False)["pos"].transform("first").values
    is_first=first==z["pos"].values
    rank=np.zeros(len(z), dtype=np.int64)
    rank[is_first]=z.loc[is_first].groupby("scene", sort=False).cumcount().values
    return -(rank[first]+1)


def set_0_identity_to_negative_vectorized(df, field="identity"):
    """
    set_0_identity_to_negative without a Python loop per row: the same table (rows, values, index, order, the column
    scene). The loop's logs/<scene>_<frame>_status.txt (one yaml per scene, read by nothing) are not written.
    """
    frame_number_with_missing_flies=df.loc[df["local_identity"]==0, "frame_number"].unique()
    shape=df.shape
    missing=df["frame_number"].isin(frame_number_with_missing_flies)
    df_ok=df.loc[~missing].copy()
    df_not_ok=df.loc[missing].copy()
    del df

    if df_not_ok.shape[0] > 0:
        df_not_ok.sort_values(["frame_number", "fragment"], inplace=True)
        scene=np.cumsum(np.concatenate([[True], np.diff(df_not_ok["frame_number"])>1]))
        df_not_ok["scene"]=scene
        values=df_not_ok[field].values.copy()
        rows=np.flatnonzero(values==0)
        if len(rows) > 0:
            values[rows]=_negative_ids(scene[rows], df_not_ok["fragment"].values[rows], values[rows])
            df_not_ok.iloc[:, df_not_ok.columns.get_loc(field)]=values
        df=pd.concat([df_ok, df_not_ok], axis=0)
    else:
        df=df_ok

    df.sort_values(["frame_number", "fragment"], inplace=True)
    assert shape[0]==df.shape[0], f"{shape[0]}!={df.shape[0]}"
    return df


def sorted_by_frame_and_fragment(df):
    """are df's rows in the order sort_values(["frame_number", "fragment"]) gives (NaN fragments last in a frame)?"""
    frame_number=df["frame_number"].values
    fragment=df["fragment"].values.astype(float)
    if len(frame_number) < 2:
        return True
    nan_before=np.isnan(fragment[:-1])
    nan_after=np.isnan(fragment[1:])
    fragment_ok=np.where(nan_before, nan_after, nan_after | (fragment[1:] >= fragment[:-1]))
    return bool(((frame_number[1:] > frame_number[:-1]) | ((frame_number[1:]==frame_number[:-1]) & fragment_ok)).all())


def set_0_identity_to_negative_inplace(df, field="identity"):
    """
    set_0_identity_to_negative_vectorized on a table already sorted by frame and fragment (as load_data gives it),
    without splitting, concatenating and sorting it again: the rows of a frame are all on one side of the split and
    the sort is stable, so that gave back the input's order. Changes df (field, a column scene, NaN outside the frames
    with a local identity 0) and returns it; a table in another order goes through the copying version.
    """
    if not sorted_by_frame_and_fragment(df):
        return set_0_identity_to_negative_vectorized(df, field=field)
    missing_frames=df.loc[df["local_identity"]==0, "frame_number"].unique()
    if len(missing_frames)==0:
        return df
    where=np.flatnonzero(df["frame_number"].isin(missing_frames).values)
    scene=np.cumsum(np.concatenate([[True], np.diff(df["frame_number"].values[where])>1]))
    values=df[field].values.copy()
    subset=values[where]
    rows=np.flatnonzero(subset==0)
    if len(rows) > 0:
        subset[rows]=_negative_ids(scene[rows], df["fragment"].values[where][rows], subset[rows])
        values[where]=subset
    df[field]=values
    scene_column=np.full(len(df), np.nan)
    scene_column[where]=scene
    df["scene"]=scene_column
    return df
