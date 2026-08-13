#!/usr/bin/env python3

"""
Script to set up filesystem under <rootdir>/refine/ for the modified MMData
tool to manually fix the time ranges.

Usage: refine_timings_dir_setup.py <rootdir>

Requires <rootdir>/<sheet_name>_timings.pkl files for each sheet in the excel
file as well sync_grid_robust.py run with --save-offsets.

For each run there is an output directory under <rootdir>/refine/<sheet_name>_<handler_name>_<dog_name>/
It contains:
    - Each camera's video renamed to cami.mp4 where i=1..4. (symlinked to the original file to save space)
    - ranges.json file which contains the generated ranges from find_obstacle_timings.py
      for this particular run as well as the sync offsets of each video.
"""

import json
import pickle
from sync_grid_robust import *

def refine_main(root_dir: str):
    ensure_ffmpeg()

    # Load workbook to get sheet names
    xls = pd.ExcelFile(os.path.join(root_dir, SPREADSHEET_NAME), engine="openpyxl")
    for sheet_name in xls.sheet_names:
        # get all the data as well as the offsets
        try:
            df = pd.read_csv(os.path.join(root_dir, f"{sheet_name}_offsets.csv"))
        except FileNotFoundError:
            print(f"[Sheet {sheet_name}] couldn't find {sheet_name}_offsets.csv; skipping")
            continue
        with open(os.path.join(root_dir, f"{sheet_name}_timings.pkl"), 'rb') as f:
            timings = pickle.load(f)

        colmap = detect_mmj_columns(df)
        for (idx, row), run_timings in zip(df.iterrows(), timings):
            files, cam_fps = get_files_and_verify(root_dir, colmap, row, idx)
            if None in files or None in cam_fps:
                print(f"[Sheet {sheet_name}][Row {idx}] skipping due to previous errors.")
                continue

            # output dir
            out_dir = os.path.join(root_dir, "refine", f"{sheet_name}_{row['Handler']}_{row['Dog']}")
            os.makedirs(out_dir, exist_ok=True)
            print(f"[Sheet {sheet_name}][Row {idx}]Saving to {out_dir}")
            
            if pd.isna(df.loc[idx, "cut_to_s"]):
                print(f"[Sheet {sheet_name}][Row {idx}] missing cut_to_s; skipping")
                continue
            cut_to_s = row["cut_to_s"]

            # get all the offsets and cut_to_s
            offsets = []
            for j, file in enumerate(files):
                offset_s_col = f"MMJ{j+1} offset_s"
                if pd.isna(df.loc[idx, offset_s_col]):
                    print(f"[Sheet {sheet_name}][Row {idx}][Cam {j+1}] missing offset_s; skipping")
                    break
                offsets.append(row[offset_s_col])
                out_path = os.path.join(out_dir, f"cam{j+1}.mp4")
                print(out_path)
                if os.path.exists(out_path):
                    os.unlink(out_path)
                os.symlink(os.path.abspath(file), out_path)
            if len(offsets) != 4 or cut_to_s is None:
                print(f"[Sheet {sheet_name}][Row {idx}] missing offsets or cut_to_s, deleting {out_dir}")
                shutil.rmtree(out_dir)
                continue

            processed_timings = run_timings.copy()
            # get rid of np arrays for serialization
            for i in range(len(run_timings)):
                for j in range(len(run_timings[i])):
                    run_timings[i][j]["sequences"] = run_timings[i][j]["sequences"].tolist()
            ranges = {"cam_fps": cam_fps, "offsets": offsets, "timings": processed_timings}
            # create the ranges.json
            with open(os.path.join(out_dir, "ranges.json"), 'w') as f:
                json.dump(ranges, f)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: refine_timings_dir_setup.py <rootdir>")
        sys.exit(1)
    refine_main(sys.argv[1])
