#!/usr/bin/env python3

"""
Script to generate estimates of when obstacles are being taken for a
particular sheet from the Excel file using the bounding boxes created
from `create_obstacle_boundaries.py`. Outputs frame indices for each camera's
video by run of when an obstacle might have been taken.

Usage: find_obstacle_timings.py <rootdir> <sheet_idx>

rootdir: same as sync_grid_robust.py
sheet_idx: same as create_obstacle_boundaries.py

Saves the time ranges to <rootdir>/<sheet_name>_timings.pkl

The file contains a list with an element for each run. For each run there's:
    - a list for each camera on that run:
        - a list of dictionaries for each time sequence with fields:
            - class: the obstacle type
            - sequences: a list of [star, end) tuples indicating ranges when
                         the obstacle might have been taken
"""

OFFSET_COL_MAP = ["MMJ1 offset_s", "MMJ2 offset_s", "MMJ3 offset_s", "MMJ4 offset_s"]
PIXEL_CUTOFF = 20
SCORE_THRESHOLD = 25
MIN_SEQUENCE_LENGTH_S = 0.2

import cv2
import pickle
from sync_grid_robust import *
from create_obstacle_boundaries import load_obstacle_boundaries

def repeated_sequence_indices(mask: np.ndarray, val, min_length: int) -> np.ndarray:
    """ Returns pairs of indices [start, end) where val repeats only including those with a minimum length. """
    sequences = []
    
    start = None
    for i, v in enumerate(mask):
        if v == val and start is None:
            start = i
        elif start is not None and v != val:
            if i - start >= min_length:
                sequences.append((start, i))
            start = None
    return np.array(sequences)

def find_obstacle_timings_main(root_dir, sheet_idx):
    ensure_ffmpeg()
    cam_boxes = load_obstacle_boundaries(root_dir, sheet_idx)
    xls = pd.ExcelFile(os.path.join(root_dir, SPREADSHEET_NAME), engine="openpyxl")
    try:
        sheet_name = xls.sheet_names[sheet_idx]
    except:
        print("Sheet idx", sheet_idx, "not found.")
        quit()
    df = pd.read_csv(os.path.join(root_dir, f"{sheet_name}_offsets.csv"))
    colmap = detect_mmj_columns(df)
    
    # ranges by run by box by cam
    course_ranges = []
    for idx, row in df.iterrows():
        files, cam_fps = get_files_and_verify(root_dir, colmap, row, idx)
        if None in files or None in cam_fps:
            print(f"[Row {idx}] skipping due to previous errors.")
            continue

        # make sure we have the offsets
        if pd.isna(row[OFFSET_COL_MAP]).any():
            print(f"[Row {idx}] missing one or more sync offsets; skipping.")
            continue
        else:
            offsets = np.array(row[OFFSET_COL_MAP])

        # ranges by box by cam
        run_ranges = []
        # find all changes in each bounding box by camera
        for j, (file, cam) in enumerate(zip(files, cam_boxes)):
            vid = cv2.VideoCapture(file) #pyright: ignore
            full_ref_frame = cam["frame"]
            full_ref_frame = cv2.cvtColor(full_ref_frame, cv2.COLOR_BGR2GRAY)
            # ranges by box
            box_scores = [(ty, []) for _, ty in cam["class"]]
            frame_count = 0
            # get frame scores for each box frame by frame
            while vid.isOpened():
                success, cmp_frame = vid.read()
                if not success:
                    print(f"[Row {idx}][Cam {j+1}] error reading frame {frame_count}")
                    break
                frame_count += 1
                cmp = cv2.cvtColor(cmp_frame, cv2.COLOR_BGR2GRAY)
                for i, ((x, y, w, h), obstacle_type) in enumerate(cam["class"]):
                    ref_frame = full_ref_frame[y:y+h, x:x+w]
                    cmp_frame = cmp[y:y+h, x:x+w]
                    diff = cv2.absdiff(ref_frame, cmp_frame)

                    # map differing pixels above the threshold to 255 else 0
                    _, mask = cv2.threshold(diff, PIXEL_CUTOFF, 255, cv2.THRESH_BINARY)
                    # compute the similarity score as the average 'different' pixels
                    box_scores[i][1].append(mask.mean())
            # go through each box again and find sequences of time where the roi is disturbed
            cam_ranges = []
            for obstacle_type, scores in box_scores:
                # find time ranges where score is above threshold
                mask = np.array(scores) > SCORE_THRESHOLD
                min_length = int(MIN_SEQUENCE_LENGTH_S * cam_fps[j]) #pyright: ignore
                sequences = repeated_sequence_indices(mask, val=True, min_length=min_length)
                # make sure all sequences are aligned by camera
                sequences += int(offsets[j] * cam_fps[j])
                cam_ranges.append({"class": obstacle_type, "sequences": sequences})
            run_ranges.append(cam_ranges)
        course_ranges.append(run_ranges)
    print(course_ranges)
    path = os.path.join(root_dir, f"{sheet_name}_timings.pkl")
    with open(path, 'wb') as f:
        pickle.dump(course_ranges, f)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: find_obstacle_timings.py <rootdir> <sheet_idx>")
        sys.exit(1)
    try:
        sheet_idx = int(sys.argv[2])
    except ValueError:
        print("sheet_idx must be an integer")
        sys.exit(1)
    find_obstacle_timings_main(sys.argv[1], sheet_idx)
