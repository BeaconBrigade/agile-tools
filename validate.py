#!/usr/bin/env python3


from sync_grid_robust import *


def generate_templates(root_dir: str, max_rows: int = -1):
    ensure_ffmpeg()

    # Load workbook (first sheet name for suffix)
    xls = pd.ExcelFile(os.path.join(root_dir, SPREADSHEET_NAME), engine="openpyxl")
    for sheet_name in xls.sheet_names:
        print(f"Doing sheet {sheet_name}")
        df = pd.read_excel(xls, sheet_name=sheet_name)

        colmap = detect_mmj_columns(df)  # {"1": "...", ...}
        count = 0
        for idx, row in df.iterrows():
            if count == max_rows:
                print(f"Completed {count} rows; terminating")
                quit()
            count += 1
            files, cam_fps = get_files_and_verify(root_dir, colmap, row, idx)

            if None in files or None in cam_fps:
                print(f"[Row {idx}] fail")
            else:
                print(f"[Row {idx}] pass :)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python validate.py <rootdir>")
        sys.exit(1)
    generate_templates(sys.argv[1])
