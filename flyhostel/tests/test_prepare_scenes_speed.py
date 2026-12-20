"""
Prepare scenes (make-identogram + auto-annotate-qc) without the slow loops: each faster function gives what the code
it replaces gave (same rows, values, order and index), on random tables with the cases real data has.
"""
import numpy as np
import pandas as pd

from flyhostel.data.human_validation.utils import frame_slices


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


# ---------------------------------------------------------------------------------------------------------------
# make-identogram + auto-annotate-qc end to end on the synthetic recording, made harder to track
# ---------------------------------------------------------------------------------------------------------------
import glob
import os
import sqlite3

import pytest

from flyhostel.tests import synthetic_experiment as synthetic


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
