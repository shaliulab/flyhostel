"""
Prepare scenes (make-identogram + auto-annotate-qc) without the slow loops: each faster function gives what the code
it replaces gave (same rows, values, order and index), on random tables with the cases real data has.
"""
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from flyhostel.data.human_validation.utils import frame_slices
from flyhostel.tests import synthetic_experiment as synthetic


def tracking_table(rng, n_frames=400, number_of_animals=3, first_frame=0):
    """rows (frame_number, in_frame_index, ...) sorted by frame_number, some frames without rows, some with fewer flies"""
    rows=[]
    for frame_number in range(first_frame, first_frame+n_frames):
        n=number_of_animals if rng.random() > 0.15 else int(rng.integers(0, number_of_animals+2))
        for i in range(n):
            rows.append((frame_number, i))
    df=pd.DataFrame(rows, columns=["frame_number", "in_frame_index"])
    df["x"]=rng.random(len(df))*100
    return df


def test_frame_slices_as_masks():
    rng=np.random.default_rng(0)
    df=tracking_table(rng)
    df.index=df.index*3+7   # an index other than 0..n-1 is kept
    firsts=rng.integers(-20, 420, 200)
    lasts=firsts+rng.integers(-3, 40, 200)
    slices=frame_slices(df, firsts, lasts)
    assert len(slices)==200
    for first, last, got in zip(firsts, lasts, slices):
        expected=df.loc[(df["frame_number"] >= first) & (df["frame_number"] <= last)]
        pd.testing.assert_frame_equal(got, expected)


def test_frame_slices_unsorted_table():
    rng=np.random.default_rng(1)
    df=tracking_table(rng).sample(frac=1, random_state=1)
    for (first, last), got in zip([(10, 30), (0, 0), (500, 600)], frame_slices(df, [10, 0, 500], [30, 0, 600])):
        pd.testing.assert_frame_equal(got, df.loc[(df["frame_number"] >= first) & (df["frame_number"] <= last)])


def test_frame_slices_empty():
    df=pd.DataFrame({"frame_number": np.array([], dtype=np.int64)})
    assert [len(s) for s in frame_slices(df, [0, 5], [3, 9])]==[0, 0]


def qc_table(rng, number_of_animals, n_frames=600, chunksize=50):
    """make-identogram's table before the QC: local identities (0, repeated, out of range at times), fragments that
    change, YOLOv7 rows (modified), frames with fewer / more flies and frames without any (the NaN rows of
    annotate_nan_frames)"""
    rows=[]
    fragments=list(range(number_of_animals))
    next_fragment=number_of_animals
    for frame_number in range(n_frames):
        if rng.random() < 0.03:
            rows.append((frame_number, np.nan, 0, np.nan, np.nan, 0.0, 0.0))
            continue
        if rng.random() < 0.05:
            fragments[int(rng.integers(number_of_animals))]=next_fragment
            next_fragment+=1
        n=number_of_animals if rng.random() > 0.08 else int(rng.integers(1, number_of_animals+2))
        lids=list(rng.permutation(number_of_animals)+1) if number_of_animals > 1 else [0]
        for i in range(n):
            lid=lids[i % len(lids)]
            if rng.random() < 0.03:
                lid=int(rng.integers(0, number_of_animals+2))
            fragment=fragments[i % number_of_animals] if rng.random() > 0.01 else np.nan
            rows.append((frame_number, float(lid), lid, fragment, float(rng.random() < 0.01), rng.random()*500, rng.random()*500))
    df=pd.DataFrame(rows, columns=["frame_number", "identity", "local_identity", "fragment", "modified", "x", "y"])
    df["chunk"]=df["frame_number"]//chunksize
    return df


@pytest.mark.parametrize("number_of_animals", [1, 2, 6])
def test_frame_qc_as_the_loop(number_of_animals, tmp_path, monkeypatch):
    from flyhostel.data.human_validation.qc import analyze_experiment, analyze_experiment_vectorized
    monkeypatch.chdir(tmp_path)   # analyze_experiment writes its log there
    df=qc_table(np.random.default_rng(number_of_animals), number_of_animals)
    before=df.copy()
    got=analyze_experiment_vectorized(df, number_of_animals=number_of_animals, chunksize=50)
    pd.testing.assert_frame_equal(df, before)
    expected=analyze_experiment(df.copy(), number_of_animals=number_of_animals, chunksize=50, n_jobs=1)
    assert len(got)==600 and not got["qc"].all() and got["qc"].any()
    pd.testing.assert_frame_equal(got.reset_index(drop=True), expected.reset_index(drop=True))


def random_scene(rng, number_of_animals, chunksize=100):
    """a scene as auto-annotate-qc gives it to scene_qc: id (local identity), frame_number, centroids, in_frame_index,
    fragment; flies missing at times, fragments broken once or more, NaN fragments, a chunk boundary in some"""
    first=int(rng.integers(0, 3*chunksize))
    length=int(rng.choice([1, 2, 5, 20, 60]))
    fragments=list(range(number_of_animals))
    rows=[]
    breaks=int(rng.choice([0, 0, 1, 1, 2, 4]))
    break_frames=set(rng.integers(first, first+length, breaks).tolist())
    for frame_number in range(first, first+length):
        if frame_number in break_frames:
            fragments[int(rng.integers(number_of_animals))]+=1000
        for i in range(number_of_animals):
            if rng.random() < 0.04:
                continue
            fragment=fragments[i] if rng.random() > 0.02 else np.nan
            lid=i+1 if number_of_animals > 1 else 0
            if rng.random() < 0.02:
                lid=int(rng.integers(-2, number_of_animals+1))
            rows.append((lid, frame_number, rng.random()*500, rng.random()*500, i, fragment))
    scene=pd.DataFrame(rows, columns=["id", "frame_number", "centroid_x", "centroid_y", "in_frame_index", "fragment"])
    scene["fragment"]=scene["fragment"].astype(float)
    return scene


def test_scene_qc_as_before():
    """scene_qc_fast gives scene_qc's dict, written to scene_qc.csv byte for byte"""
    pytest.importorskip("cupy")
    from flyhostel.data.human_validation.scene_qc import scene_qc, scene_qc_fast
    rng=np.random.default_rng(3)
    expected=[]
    got=[]
    for k in range(300):
        number_of_animals=int(rng.choice([1, 2, 3, 6]))
        scene=random_scene(rng, number_of_animals)
        if len(scene)==0:
            continue
        expected.append(scene_qc(scene.copy(), number_of_animals, chunksize=100))
        got.append(scene_qc_fast(scene.copy(), number_of_animals, chunksize=100))
    assert len(got) > 250
    assert pd.DataFrame(got).to_csv()==pd.DataFrame(expected).to_csv()
    # the cases are there
    table=pd.DataFrame(got)
    assert table["pass"].any() and (~table["pass"]).any()
    assert set(table["n_failed_fragments"].dropna()) >= {0, 1, 2}
    assert (table["between_chunks"]==1).any() and (table["broken"]==1).any()


def identity_table(rng, n_frames=500, number_of_animals=4):
    """load_data's table: sorted by frame and fragment, local identity 0 in stretches of frames, NaN fragments"""
    rows=[]
    zero=False
    for frame_number in range(n_frames):
        if rng.random() < 0.05:
            zero=not zero
        for i in range(number_of_animals):
            if rng.random() < 0.03:
                continue
            fragment=float(i*10 + frame_number//60) if rng.random() > 0.03 else np.nan
            lid=0 if zero and i < 2 and rng.random() < 0.9 else i+1
            rows.append((frame_number, i, lid, fragment, rng.random()))
    df=pd.DataFrame(rows, columns=["frame_number", "in_frame_index", "local_identity", "fragment", "x"])
    df["identity"]=df["local_identity"]
    return df.sort_values(["frame_number", "fragment"])


def test_set_0_identity_as_the_loop(tmp_path, monkeypatch):
    from flyhostel.data.human_validation import set_0_identity as s0
    monkeypatch.chdir(tmp_path)
    os.makedirs("logs")   # the loop writes one yaml per scene there
    rng=np.random.default_rng(5)
    for k in range(4):
        df=identity_table(rng)
        expected=s0.set_0_identity_to_negative(df.copy(), field="local_identity", n_jobs=1)
        assert (expected["local_identity"] < 0).any() and expected["fragment"].isna().any()
        pd.testing.assert_frame_equal(s0.set_0_identity_to_negative_vectorized(df.copy(), field="local_identity"), expected)
        pd.testing.assert_frame_equal(s0.set_0_identity_to_negative_inplace(df.copy(), field="local_identity"), expected)
        # in another order the in-place version goes through the copying one
        shuffled=df.sample(frac=1, random_state=k)
        expected=s0.set_0_identity_to_negative(shuffled.copy(), field="local_identity", n_jobs=1)
        pd.testing.assert_frame_equal(s0.set_0_identity_to_negative_inplace(shuffled.copy(), field="local_identity"), expected)
    # no local identity 0: unchanged, no column scene, as the loop
    df=identity_table(rng)
    df.loc[df["local_identity"]==0, "local_identity"]=7
    pd.testing.assert_frame_equal(s0.set_0_identity_to_negative_inplace(df.copy(), field="local_identity"),
                                  s0.set_0_identity_to_negative(df.copy(), field="local_identity", n_jobs=1))


@pytest.mark.parametrize("null_part", [False, True])
def test_parallel_load_as_load_data(experiment_copy, null_part):
    from flyhostel.data.human_validation.utils import load_data, load_data_parallel, TRACKING_FIELDS
    if null_part:
        # a part where a column is all NULL (object there, float64 in the whole read)
        with sqlite3.connect(synthetic.dbfile_path(experiment_copy)) as conn:
            conn.execute(f"UPDATE ROI_0 SET modified=NULL WHERE frame_number < {synthetic.CHUNKSIZE}")
    expected=load_data(synthetic.EXPERIMENT, TRACKING_FIELDS, 0, synthetic.N_FRAMES)
    got=load_data_parallel(synthetic.EXPERIMENT, TRACKING_FIELDS, 0, synthetic.N_FRAMES, n_jobs=2, chunks_per_part=1)
    assert len(got)==2*synthetic.N_FRAMES
    pd.testing.assert_frame_equal(got, expected)
    # ranges not starting / ending at a part's edge
    pd.testing.assert_frame_equal(
        load_data_parallel(synthetic.EXPERIMENT, TRACKING_FIELDS, 7, 101, n_jobs=3, chunks_per_part=1),
        load_data(synthetic.EXPERIMENT, TRACKING_FIELDS, 7, 101))


# ---------------------------------------------------------------------------------------------------------------
# make-identogram + auto-annotate-qc end to end on the synthetic recording, made harder to track
# ---------------------------------------------------------------------------------------------------------------
import glob


def troubled(basedir):
    """The synthetic dbfile with what makes scenes: a fly without local identity (frames 10-12), a fly not found
    (frames 1, 30 and 117), a fragment changing (frame 40), YOLOv7's frame 73 is there already"""
    with sqlite3.connect(synthetic.dbfile_path(basedir)) as conn:
        conn.execute("UPDATE IDENTITY SET local_identity=0 WHERE frame_number BETWEEN 10 AND 12 AND in_frame_index=1")
        for frame_number in (1, 30, 117):
            conn.execute(f"DELETE FROM ROI_0 WHERE frame_number={frame_number} AND in_frame_index=0")
            conn.execute(f"DELETE FROM IDENTITY WHERE frame_number={frame_number} AND in_frame_index=0")
        conn.execute("UPDATE ROI_0 SET fragment=fragment+100 WHERE frame_number BETWEEN 40 AND 59 AND in_frame_index=0")
    return basedir


def prepare_scenes(folder, monkeypatch, videos=True, loops=False):
    """make-identogram then auto-annotate-qc, as the validator's Prepare scenes runs them (cwd = the folder)"""
    from flyhostel.data.human_validation.main import annotate_for_validation
    from flyhostel.data.human_validation.scene_qc import annotate_scene_quality
    os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
    monkeypatch.chdir(folder)
    monkeypatch.setenv("FLYHOSTEL_VALIDATION_LOOPS", "1" if loops else "0")
    annotate_for_validation(synthetic.EXPERIMENT, folder, format=".mp4", time_window_length=0.002, n_jobs=1,
                            cache=True, videos=videos)
    annotate_scene_quality(synthetic.EXPERIMENT, folder, n_jobs=1)


def outputs(folder):
    """what the validator reads (scene_qc.csv), the machine QC index, the tracking export and each scene's csv"""
    names=["scene_qc.csv", f"{synthetic.EXPERIMENT}_machine-qc-index-0.002-s.csv",
           f"{synthetic.EXPERIMENT}_tracking_data.feather"]
    names+=sorted(os.path.relpath(p, folder) for p in glob.glob(os.path.join(folder, "movies", "*.mp4.csv")))
    out={}
    for name in names:
        with open(os.path.join(folder, name), "rb") as handle:
            out[name]=handle.read()
    return out


@pytest.fixture
def prepare_modules(monkeypatch):
    pytest.importorskip("cupy")   # scene_qc
    pytest.importorskip("idtrackerai_validator_server.backend")   # video.py draws with it
    from imgstore.interface import VideoCapture
    from flyhostel.data.human_validation import video
    # generate_validation_video opens the store at chunk 50, which the synthetic recording (3 chunks) lacks: every
    # video failed (the error is logged, not raised) and no scene was made. Open it at chunk 0 here
    monkeypatch.setattr(video, "VideoCapture", lambda store_path, chunk: VideoCapture(store_path, 0))


def test_same_outputs_as_the_loops(prepare_modules, experiment_copy, tmp_path, monkeypatch):
    """the numpy versions and --no-videos give what the loops with videos gave"""
    troubled(experiment_copy)
    before=str(tmp_path / "loops")
    after=str(tmp_path / "numpy")
    prepare_scenes(before, monkeypatch, videos=True, loops=True)
    prepare_scenes(after, monkeypatch, videos=False, loops=False)
    a=outputs(before)
    b=outputs(after)
    assert sorted(a)==sorted(b) and len(a)==9
    for name in a:
        assert a[name]==b[name], name


def test_no_videos_same_scenes(prepare_modules, experiment_copy, tmp_path, monkeypatch):
    troubled(experiment_copy)
    with_videos=str(tmp_path / "videos")
    without=str(tmp_path / "no_videos")
    prepare_scenes(with_videos, monkeypatch, videos=True)
    prepare_scenes(without, monkeypatch, videos=False)
    a=outputs(with_videos)
    b=outputs(without)
    assert sorted(a)==sorted(b)
    # frame 1 (from -1), 30, 40, the chunk boundary, YOLOv7's 73, 117 (to the last tracked frame, 119)
    assert len([n for n in a if n.endswith(".mp4.csv")])==6
    for name in a:
        assert a[name]==b[name], name
    made=sorted(os.path.basename(p) for p in glob.glob(os.path.join(without, "movies", "*.mp4")))
    # only the scene starting before the first frame (frame 1 - 2) is made with its video
    assert made==[f"{synthetic.EXPERIMENT}_-00001_-000000001.mp4"], made
    # CVAT's export-images works on the run with videos, and says why it cannot on the other
    from flyhostel.data.human_validation.export import export_images
    from flyhostel.data.human_validation.constants import IMAGES_FOLDER
    export_images(with_videos, synthetic.EXPERIMENT, 1)
    assert len(glob.glob(os.path.join(with_videos, IMAGES_FOLDER, "*", "*.png"))) >= 5
    with pytest.raises(FileNotFoundError, match="--no-videos"):
        export_images(without, synthetic.EXPERIMENT, 1)
