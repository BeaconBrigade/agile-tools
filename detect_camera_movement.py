#!/usr/bin/env python

"""
Script to decide if the cameras are moving. Outputs mean scores which are
the percentage of pixels which match between runs on first video frame.

Usage: detect_camera_movement.py <rootdir>
"""

from sync_grid_robust import *
import cv2

def count_same_ratio(x_g: np.ndarray, y_g: np.ndarray):
    """ Return percentage of pixels which match (with an arbitrary threshold) between frames. (Expects greyscale converted) """
    diff = x_g - y_g
    threshold = 10 # arbitrary threshold of where pixel values are considered the same [1-255]
    count = (diff < threshold).sum() # count 'matching' pixels
    ratio = count / x_g.size
    # cv2.imshow(f"{ratio}", diff)
    # cv2.waitKey(0)
    return ratio

def optical_flow_movement(ref_g: np.ndarray, ref_feat: cv2.typing.MatLike, y_g: np.ndarray):
    """ Uses Lucas-Kanade optical flow to track movement between runs, then returns mean euclidean distance between features. """
    # params stolen from opencv tutorial
    y_feat, st, err = cv2.calcOpticalFlowPyrLK(ref_g, y_g, ref_feat, None, winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    good_y = y_feat[st==1]
    good_ref = ref_feat[st==1]
    norms = [np.linalg.norm(y-r) for y, r in zip(good_y, good_ref)]
    mean_movement = np.mean(norms)
    return mean_movement

def summarize_scores(scores: list, name: str):
    mean_scores = [np.mean(cam, axis=0).item() for cam in scores]
    std_scores = [np.std(cam, axis=0).item() for cam in scores]
    max_scores = [np.max(cam).item() for cam in scores]
    min_scores = [np.min(cam).item() for cam in scores]
    def display_arr(arr):
        formatted = [f"{x:.2f}" for x in arr]
        return f'[{", ".join(formatted)}]'
    print(f"\t{name}:")
    print("\t- Mean:\t", display_arr(mean_scores))
    print("\t- Std:\t", display_arr(std_scores))
    print("\t- Max:\t", display_arr(max_scores))
    print("\t- Min:\t", display_arr(min_scores))

def camera_movement_main(root_dir: str):
    ensure_ffmpeg()

    FEATURE_PARAMS = {"maxCorners" : 100, "qualityLevel": 0.3, "minDistance": 7, "blockSize": 7}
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

        proportions = []
        movements = []
        for i, cam_files in enumerate(run_files):
            proportions.append([])
            movements.append([])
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
            ref_g = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
            ref_features = cv2.goodFeaturesToTrack(ref_g, mask = None, **FEATURE_PARAMS)
            for j, cmp_file in enumerate(cam_files):
                if j == ref_idx:
                    continue
                # again, should load since we verified everything before
                cmp = cv2.VideoCapture(cmp_file)
                success, cmp_frame = cmp.read()
                if not success:
                    print(f"[Row {j}] Couldn't read frame, skipping row.")
                    continue
                cmp_g = cv2.cvtColor(cmp_frame, cv2.COLOR_BGR2GRAY)
                match_proportion = count_same_ratio(ref_g, cmp_g)
                mean_movement = optical_flow_movement(ref_g, ref_features, cmp_g)
                proportions[i].append(match_proportion)
                movements[i].append(mean_movement)

        print(f"Scores by camera for {sheet_name}:")
        summarize_scores(proportions, "Match proportion")
        summarize_scores(movements, "Mean feature movement (pixels)")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: detect_camera_movement.py <rootdir>")
        sys.exit(1)
    camera_movement_main(sys.argv[1])
