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
            # Build absolute video paths
            files = []
            for cam in ["1","2","3","4"]:
                fname = str(row.get(colmap[cam], "")).strip() + ".MP4"
                if not fname or fname.lower() == "nan":
                    print(f"[Row {idx}] Missing filename for MMJ{cam}; skipping.")
                    files = []
                    break
                files.append(os.path.join(root_dir, DIR_MAP[cam], fname))
            if not files:
                continue

            # Quick file existence check
            if any(not os.path.exists(p) for p in files):
                print(f"[Row {idx}] One or more files missing; skipping.")
                continue

            # Validate audio & fps
            problems = []
            for i, p in enumerate(files):
                if not has_audio_stream(p):
                    problems.append(f"cam{i+1} no-audio")
                fps = get_avg_fps(p)
                if fps < 30.0:
                    problems.append(f"cam{i+1} ({p}) low-fps {fps:.2f} (timelapse?)")
            if problems:
                print(f"[Row {idx}] fail: {problems}")
            else:
                print(f"[Row {idx}] pass :)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python validate.py <rootdir>")
        sys.exit(1)
    generate_templates(sys.argv[1])
