#!/usr/bin/env python3

"""
Tool to quickly draw rectangular boundaries for obstacles for each camera for a particular
course.

Usage: create_obstacle_boundaries.py <rootdir> <sheet_idx>

rootdir:   Same as `sync_grid_robust.py`
sheet_idx: The index of which sheet in the excel file to make boundaries for.

Saves boundaries to <rootdir>/<sheet_name>_boundaries.pkl

Saves a dictionary for each camera with the following fields:
    - 'frame' the reference frame
    - 'class' an array of tuples containing (roi, obstactle_type)
        - roi: is a tuple of four integers corresponding to (x, y, width, height)
        - obstacle_type: string describing which obstacle the boundary is for
"""

import cv2
import pickle
from sync_grid_robust import *

CLASSIFICATIONS = ["jump", "tunnel", "dogwalk", "teeter", "aframe", "weave", "tire"]

def ask_for_obstacle_type() -> str | None:
    print("Which obstacle was it? Type q to cancel")
    text = [f"\t{i+1}. {name}" for i, name in enumerate(CLASSIFICATIONS)]
    print('\n'.join(text))
    while True:
        n = input("number: ")
        if n == 'q':
            return None
        try:
            i = int(n)
            if i == 0:
                continue
            ty = CLASSIFICATIONS[i-1]
            return ty
        except ValueError as e:
            print(e)
        except IndexError as e:
            pass

def load_obstacle_boundaries(root_dir: str, sheet_idx: int, regenerate: bool = False) -> list[dict]:
    """
    Loads boundaries from <rootdir>/<sheet_name>_boundaries.pkl or creates it.
    <regenerate> forces regeneration.
    """
    # Load workbook (first sheet name for suffix)
    xls = pd.ExcelFile(os.path.join(root_dir, SPREADSHEET_NAME), engine="openpyxl")
    try:
        sheet_name = xls.sheet_names[sheet_idx]
    except:
        print("Sheet idx", sheet_idx, "not found.")
        quit()
    print("Using sheet", sheet_name)
    df = pd.read_excel(xls, sheet_name=sheet_name)

    FILE_NAME = f"{sheet_name}_boundaries.pkl"
    path = os.path.join(root_dir, FILE_NAME)
    if regenerate or not os.path.exists(path):
        boundaries = create_obstacle_boundaries(root_dir, df)
        with open(path, 'wb') as f:
            pickle.dump(boundaries, f)
    else:
        with open(path, 'rb') as f:
            boundaries = pickle.load(f)
    return boundaries

def read_nth_frame(vid: cv2.VideoCapture, n: int):
    frame = None
    for _ in range(n):
        success, frame = vid.read()
        if not success:
            return None
    return frame

def create_obstacle_boundaries(root_dir: str, df: pd.DataFrame) -> list[dict]:
    ensure_ffmpeg()
    colmap = detect_mmj_columns(df)

    # find first alright set of files to do bounding boxes on
    boxes = [{}, {}, {}, {}]
    for idx, row in df.iterrows():
        files, cam_fps = get_files_and_verify(root_dir, colmap, row, idx)
        if None in files or None in cam_fps:
            print(f"[Row {idx}] skipping due to previous errors.")
            continue

        # collect a frame from each camera
        frames = []
        for j, file in enumerate(files):
            vid = cv2.VideoCapture(file) #pyright: ignore
            # find a good reference frame
            frame_to_read = 1
            while True:
                frame = read_nth_frame(vid, frame_to_read)
                cv2.destroyAllWindows()
                if frame is not None:
                    cv2.imshow("Is this a good reference frame?", frame)
                    cv2.waitKey(10)
                    if input(f"[Cam {j+1}] Is this a good reference frame [y/N]: ") != 'y':
                        print(f"[Cam {j+1}] Moving 0.5s further into video.")
                        frame_to_read += int(cam_fps[j] * 0.5) #pyright: ignore
                        continue
                    boxes[j]["frame"] = frame
                    boxes[j]["class"] = []
                    frames.append(frame)
                    break
                else:
                    print(f"[Row {idx}] couldn't read frame from cam {j+1}")
                    break
        if len(frames) != 4:
            print(f"[Row {idx}] skipping due to previous errors.")
            continue
        # make sure the old questions are gone
        cv2.destroyAllWindows()

        for frame, box in zip(frames, boxes):
            drawing = frame.copy()
            while True:
                roi = cv2.selectROI("Draw obstacle boundary. (Press 'c' when done)", drawing)
                if roi == (0, 0, 0, 0):
                    break
                obstacle_type = ask_for_obstacle_type()
                if obstacle_type is None:
                    continue
                roi = np.array(roi)
                # draw the rectangles in blue as a visual aid
                cv2.rectangle(drawing, tuple(roi[:2]), tuple(roi[:2]+roi[2:]), (255, 0, 0), 2)
                cv2.putText(drawing, obstacle_type, (roi[0]+roi[2]-len(obstacle_type)*16, roi[1]-12), cv2.FONT_HERSHEY_COMPLEX, 1.0, (255, 0, 0), 1)
                print("Identified", obstacle_type, "at", roi)
                box["class"].append((roi, obstacle_type))
                cv2.destroyAllWindows()

        # we only need to make bounding boxes once
        break
    return boxes

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: create_obstacle_boundaries.py <rootdir> <sheet_idx>")
        sys.exit(1)
    try:
        sheet_idx = int(sys.argv[2])
    except ValueError:
        print("sheet_idx must be an integer")
        sys.exit(1)
    load_obstacle_boundaries(sys.argv[1], sheet_idx, True)
