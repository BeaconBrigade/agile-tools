"""
Tool to quickly draw rectangular boundaries for obstacles for each camera for a particular
course.

Usage: create_obstacle_boundaries.py <rootdir> <sheet_idx>

rootdir:   Same as `sync_grid_robust.py`
sheet_idx: The index of which sheet in the excel file to make boundaries for.

Saves boundaries to <rootdir>/<sheet_name>_boundaries.pkl
"""

import cv2
import pickle
from sync_grid_robust import *

CLASSIFICATIONS = ["dogwalk", "jump", "tunnel", "teeter", "a-frame", "weaves"]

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

def load_obstacle_boundaries(root_dir: str, sheet_idx: int, regenerate: bool = False) -> list[list[tuple[tuple[int], str]]]:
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

def create_obstacle_boundaries(root_dir: str, df: pd.DataFrame) -> list[list[tuple[tuple[int], str]]]:
    colmap = detect_mmj_columns(df)

    # find first alright set of files to do bounding boxes on
    boxes = [[], [], [], []]
    for idx, row in df.iterrows():
        files, cam_fps = get_files_and_verify(root_dir, colmap, row, idx)
        if None in files or None in cam_fps:
            print(f"[Row {idx}] skipping due to previous errors.")
            continue

        # collect a frame from each camera
        frames = []
        for j, file in enumerate(files):
            vid = cv2.VideoCapture(file) #pyright: ignore
            success, frame = vid.read()
            if success:
                frames.append(frame)
            else:
                print(f"[Row {idx}] couldn't read frame from cam {j+1}")
        if len(frames) != 4:
            print(f"[Row {idx}] skipping due to previous errors.")

        for frame, box in zip(frames, boxes):
            while True:
                roi = cv2.selectROI("Draw obstacle boundary. (Press 'c' when done)", frame)
                if roi == (0, 0, 0, 0):
                    break
                obstacle_type = ask_for_obstacle_type()
                if obstacle_type is None:
                    continue
                print("Identified", obstacle_type, "at", roi)
                box.append((roi, obstacle_type))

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
