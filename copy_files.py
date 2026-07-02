#!/usr/bin/env python3

"""
Utility to copy videos from dropbox to local directory for testing.

Usage: python copy_files.py <destination_root> <source_root> <sheet_name>

note: Both roots have the same requirements as `root_dir` in `sync_grid_robust.py`.
destination_root: the root of where the files will be copied to
source_root: the root of the where the files will be copied from
"""

from sync_grid_robust import *

def copy_files_main(destination_root_dir: str, source_root_dir: str, sheet_name: str):
    ensure_ffmpeg()

    # Load workbook (first sheet name for suffix)
    xls = pd.ExcelFile(os.path.join(destination_root_dir, SPREADSHEET_NAME), engine="openpyxl")
    df = pd.read_excel(xls, sheet_name=sheet_name)

    colmap = detect_mmj_columns(df)  # {"1": "...", ...}
    name_col = detect_name_column(df)
    for idx, row in df.iterrows():
        # Build absolute video paths
        files = []
        for cam in ["1","2","3","4"]:
            fname = str(row.get(colmap[cam], "")).strip() + ".MP4"
            if not fname or fname.lower() == "nan":
                print(f"[Row {idx}] Missing filename for MMJ{cam}; skipping.")
                files = []
                break
            files.append(os.path.join(DIR_MAP[cam], fname))
        if not files:
            continue

        copies = 0
        for p in files:
            dest = os.path.join(destination_root_dir, p)
            if not os.path.exists(dest):
                copies += 1
                print(f"[Row {idx}] File {p} missing; Copying.")
                source = os.path.join(source_root_dir, p)
                shutil.copy(source, dest)
        if copies != 0:
            print(f"[Row {idx}] Completed copying files.")
        else:
            print(f"[Row {idx}] All files present.")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python copy_files.py <destination_root> <source_root> <sheet_name>")
        sys.exit(1)
    copy_files_main(sys.argv[1], sys.argv[2], sys.argv[3])
