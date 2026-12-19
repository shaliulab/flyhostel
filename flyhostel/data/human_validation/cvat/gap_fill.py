"""
Short identity gaps filled by interpolation after the integration

A fly whose identity has no row for 1 to MAX_GAP frames, between two of its rows in the same chunk with the same
local identity at most MAX_STEP_PX apart, is put on the straight line between them, unless another row of the
frame is within CLEAR_PX of that place (then the gap may be a crossing and stays as it is: a problem to look at).

The rows added (`validated` = INTERPOLATED, `class_name` "interpolated", no fragment) are counted and listed in
<folder>/interpolated_gaps.csv, not reported as problems. Dropping the rows with validated == 3 undoes it.

These gaps were most of the "identity N missing (1 frame)" lines of validator_problem_frames.csv
(first integration of FlyHostel3_18X_2026-11-23: 181 of the 253 gaps were 1-3 frames).
"""
import logging
import os.path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

INTERPOLATED = 3
MAX_GAP = 3
MAX_STEP_PX = 60
CLEAR_PX = 30
CLASS_NAME = "interpolated"
GAPS_FILE = "interpolated_gaps.csv"
GAP_COLUMNS = ["identity", "local_identity", "chunk", "first_frame", "last_frame", "frames", "step_px"]


def find_gaps(out, chunksize, max_gap=MAX_GAP, max_step_px=MAX_STEP_PX):
    """
    Gaps of 1..max_gap frames of each identity, between two rows of the same chunk and local identity
    at most max_step_px apart. No gap starts or ends at a frame where the identity has two rows.

    Returns a DataFrame with identity, local_identity, chunk, first_frame, last_frame (the missing frames),
    frames, step_px, and the positions before / after (x0, y0, x1, y1)
    """
    columns = GAP_COLUMNS + ["x0", "y0", "x1", "y1"]
    data = out.loc[~out["identity"].isna() & ~out["local_identity"].isna() & (out["identity"] != 0),
                   ["frame_number", "identity", "local_identity", "x", "y"]]
    if data.empty:
        return pd.DataFrame(columns=columns)
    data = data.sort_values(["identity", "frame_number"], kind="stable")
    # an identity with two rows in a frame: no gap starts or ends there
    double = data.duplicated(["frame_number", "identity"], keep=False).values
    frame = data["frame_number"].values.astype(np.int64)
    identity = data["identity"].values
    lid = data["local_identity"].values
    x = data["x"].values.astype(np.float64)
    y = data["y"].values.astype(np.float64)

    same = (identity[1:] == identity[:-1]) & (lid[1:] == lid[:-1]) & (frame[1:] // chunksize == frame[:-1] // chunksize)
    gap = frame[1:] - frame[:-1] - 1
    step = np.hypot(x[1:] - x[:-1], y[1:] - y[:-1])
    keep = same & ~double[1:] & ~double[:-1] & (gap >= 1) & (gap <= max_gap) & (step <= max_step_px)
    index = np.flatnonzero(keep)
    return pd.DataFrame({
        "identity": identity[index],
        "local_identity": lid[index],
        "chunk": frame[index] // chunksize,
        "first_frame": frame[index] + 1,
        "last_frame": frame[index + 1] - 1,
        "frames": gap[index],
        "step_px": np.round(step[index], 1),
        "x0": x[index], "y0": y[index], "x1": x[index + 1], "y1": y[index + 1],
    })[columns]


def fill_short_gaps(out, number_of_animals, chunksize, folder=None,
                    max_gap=MAX_GAP, max_step_px=MAX_STEP_PX, clear_px=CLEAR_PX):
    """
    out: the integrated table (annotate_identity's result: frame_number, x, y, fragment, chunk, local_identity,
    is_a_crossing, validated, in_frame_index, modified, class_name, frame_validated, frame_idx, identity, ...)

    Returns (out with the interpolated rows, gaps filled). When nothing is filled, out is returned as it is.
    The new rows take the next in_frame_index free in their frame (ROI_0_VAL is keyed on frame, in_frame_index).
    With folder, the gaps filled are written to <folder>/interpolated_gaps.csv.
    """
    if number_of_animals < 2 or out.empty:
        filled = pd.DataFrame(columns=GAP_COLUMNS)
        _write(filled, folder)
        return out, filled

    gaps = find_gaps(out, chunksize, max_gap=max_gap, max_step_px=max_step_px)
    rows = []
    kept = []
    if not gaps.empty:
        frames_needed = np.unique(np.concatenate([
            np.arange(first, last + 1) for first, last in zip(gaps["first_frame"], gaps["last_frame"])
        ]))
        present = out.loc[out["frame_number"].isin(frames_needed), ["frame_number", "x", "y", "in_frame_index"]]
        by_frame = {fn: group for fn, group in present.groupby("frame_number")}
        next_index = {fn: (int(group["in_frame_index"].max()) + 1 if group["in_frame_index"].notna().any() else 0)
                      for fn, group in by_frame.items()}
        added = {}  # frame -> [(x, y)] of rows added here, so two filled flies do not land on each other

        for gap in gaps.itertuples(index=False):
            n = int(gap.frames)
            planned = []
            clear = True
            for k in range(1, n + 1):
                fn = int(gap.first_frame) + k - 1
                share = k / (n + 1)
                px = gap.x0 + (gap.x1 - gap.x0) * share
                py = gap.y0 + (gap.y1 - gap.y0) * share
                others = by_frame.get(fn)
                if others is not None and len(others):
                    if (np.hypot(others["x"].values - px, others["y"].values - py) <= clear_px).any():
                        clear = False
                        break
                if any(np.hypot(ax - px, ay - py) <= clear_px for ax, ay in added.get(fn, [])):
                    clear = False
                    break
                planned.append((fn, px, py))
            if not clear:
                continue
            kept.append(gap)
            for fn, px, py in planned:
                in_frame_index = next_index.get(fn, 0)
                next_index[fn] = in_frame_index + 1
                added.setdefault(fn, []).append((px, py))
                rows.append({
                    "frame_number": fn, "x": px, "y": py, "fragment": np.nan, "chunk": float(fn // chunksize),
                    "local_identity": gap.local_identity, "is_a_crossing": False, "validated": float(INTERPOLATED),
                    "in_frame_index": float(in_frame_index), "modified": 0.0, "class_name": CLASS_NAME,
                    "frame_validated": False, "frame_idx": fn % chunksize, "identity": gap.identity,
                })

    filled = pd.DataFrame(kept, columns=gaps.columns)[GAP_COLUMNS] if kept else pd.DataFrame(columns=GAP_COLUMNS)
    _write(filled, folder)
    skipped = len(gaps) - len(filled)
    print(f"Short identity gaps (1-{max_gap} frames, <= {max_step_px} px): {len(filled)} filled by interpolation "
          f"({len(rows)} rows, validated={INTERPOLATED})"
          + (f", {skipped} left as they are (another fly within {clear_px} px)" if skipped else ""))
    if not rows:
        return out, filled

    new = pd.DataFrame(rows)
    for column in out.columns:
        if column not in new.columns:
            new[column] = np.nan
    new = new[list(out.columns)]
    for column in out.columns:
        if out[column].dtype != new[column].dtype:
            try:
                new[column] = new[column].astype(out[column].dtype)
            except (TypeError, ValueError):
                pass
    result = pd.concat([out, new], axis=0, ignore_index=True)
    result = result.sort_values("frame_number", kind="stable").reset_index(drop=True)
    return result, filled


def _write(filled, folder):
    if folder is not None:
        filled.to_csv(os.path.join(folder, GAPS_FILE), index=False)
