#!/usr/bin/env python

"""
Script to decide if the cameras are moving. Outputs mean scores which are
the percentage of pixels which match between runs on first video frame.

Usage: detect_camera_movement.py <rootdir>
"""

from sync_grid_robust import *
import cv2

def count_same_ratio(x: np.ndarray, y: np.ndarray):
    return np.count_nonzero(x - y) / x.size

def camera_movement_main(root_dir: str):
    ensure_ffmpeg()

    # Load workbook (first sheet name for suffix)
    xls = pd.ExcelFile(os.path.join(root_dir, SPREADSHEET_NAME), engine="openpyxl")
    sheet_name = xls.sheet_names[0]
    for sheet_name in xls.sheet_names:
        run_files = []
        print(f"Doing sheet {sheet_name}")
        df = pd.read_excel(xls, sheet_name=sheet_name)

        colmap = detect_mmj_columns(df)
        for idx, row in df.iterrows():
            res = get_files_and_verify(root_dir, colmap, row, idx)
            if res is None:
                continue
            files, _ = res
            run_files.append(files)

        # split files by camera
        run_files = np.array(run_files).T
        rng = np.random.default_rng()

        scores = []
        for i, cam_files in enumerate(run_files):
            scores.append([])
            # choose reference video
            ref_idx = rng.integers(0, len(cam_files))
            ref_file = cam_files[ref_idx]
            # video should load since we verified it earlier
            ref = cv2.VideoCapture(ref_file)
            # pickout frame
            success, ref_frame = ref.read()
            if not success:
                print(f"[Row 0] Couldn't read reference frame, skipping cam {i}.")
                continue
            for j, cmp_file in enumerate(cam_files):
                if j == ref_idx:
                    continue
                # again, should load since we verified everything before
                cmp = cv2.VideoCapture(cmp_file)
                success, cmp_frame = cmp.read()
                if not success:
                    print(f"[Row {j}] Couldn't read frame, skipping row.")
                    continue
                match_proportion = count_same_ratio(ref_frame, cmp_frame)
                scores[i].append(match_proportion)

        mean_scores = [np.mean(cam, axis=0).item() for cam in scores]
        std_scores = [np.std(cam, axis=0).item() for cam in scores]
        max_scores = [np.max(cam).item() for cam in scores]
        min_scores = [np.min(cam).item() for cam in scores]
        def display_arr(arr):
            formatted = [f"{x:.2f}" for x in arr]
            return f'[{", ".join(formatted)}]'
        print(f"Scores by camera for {sheet_name}:")
        print("Mean scores:\t", display_arr(mean_scores))
        print("Std scores:\t", display_arr(std_scores))
        print("Max:\t", display_arr(max_scores))
        print("Min:\t", display_arr(min_scores))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: detect_camera_movement.py <rootdir>")
        sys.exit(1)
    camera_movement_main(sys.argv[1])
