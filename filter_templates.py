#!/usr/bin/env python3

"""
Create template for match filter using manually entered data.

Usage: python filter_templates.py <rootdir> [--plot] [--save]

plot: Plots the four final camera templates. Purple is the final template, translucent
      plots are each individual run's sample, and the red plot is the first run.
save: Saves the generated templates as a pickle file in `<rootdir>/templates.pkl`

Reads manually determined frame offsets stored in the Excel sheet (same as `sync_grid_robust.py`)
to create templates of what tap tap tap sounds like.
"""

from sync_grid_robust import *

def has_3tap_column(df: pd.DataFrame) -> bool:
    """Detects if this sheet has the 3tap end frame column"""
    colmap = {}
    for col in df.columns:
        s = str(col).lower()
        m = re.search(r"\bmmj\s*([1-4]) 3tap frame end", s)
        if m and m.group(1) not in colmap:
            colmap[m.group(1)] = col
    missing = [k for k in ["1","2","3","4"] if k not in colmap]
    if missing:
        print(f"Missing MMJ columns for: {missing}. Found: {colmap}")
    return not missing

def get_templates(root_dir: str, recompute: bool = False, plot: bool = False):
    """Fetch templates from file or recompute if not found"""
    if recompute:
        return generate_templates(root_dir, plot)
    import pickle
    FILE_NAME = "templates.pkl"
    file_path = os.path.join(root_dir, FILE_NAME)
    if not os.path.exists(file_path):
        templates = generate_templates(root_dir, False)
        with open(file_path, 'wb') as f:
            pickle.dump(templates, f)
    else:
        with open(file_path, 'rb') as f:
            templates = pickle.load(f)
    return templates

def time_scored_normalized_matched_filter(sig: np.ndarray, tmt: np.ndarray, sr: int, ax) -> Tuple[float, float]:
    """Return (lag_seconds, peak_norm) using matched filter."""
    sig_z = sig - np.mean(sig); sig_z = sig_z / (np.std(sig_z)+1e-8)
    tmt_z = tmt - np.mean(tmt); tmt_z = tmt_z / (np.std(tmt_z)+1e-8)
    corr = fftconvolve(sig_z, tmt_z[::-1], mode="valid")
    indices = np.arange(len(corr), dtype=np.float64)
    # penalize later taps (arbitrary constants)
    decay_coefficient = 7.0
    max_important_samples = 50.0 * sr # scale curve by consistent length
    pass_through_samples = int(5.0 * sr) # do not scale down first x seconds
    scaling = np.exp(-indices/max_important_samples*decay_coefficient)
    scaling = np.roll(scaling, pass_through_samples)
    scaling[:pass_through_samples] = 1.0
    scores = corr * scaling
    best_idx = int(np.argmax(scores))
    x_axis = np.arange(len(corr), dtype=np.float64) / sr #####
    if ax is not None:
        ax.plot(x_axis, scores / scaling) #######
        ax.plot(x_axis, scaling * scores[best_idx] / scaling[best_idx], color='pink') # plot scaling coefs so the curve can be seen
    peak_norm = float(scores[best_idx])
    # best_lag is to the front of the template, so add length of template
    end_lag = len(tmt)
    return (best_idx + end_lag) / float(sr), peak_norm

def generate_templates(root_dir: str, plot: bool):
    """Compute templates using data in 'root_dir'"""
    ensure_ffmpeg()

    templates = [[], [], [], []]

    # Load workbook (first sheet name for suffix)
    xls = pd.ExcelFile(os.path.join(root_dir, SPREADSHEET_NAME), engine="openpyxl")
    for sheet_name in xls.sheet_names:
        print(f"Doing sheet {sheet_name}")
        df = pd.read_excel(xls, sheet_name=sheet_name)
        if not has_3tap_column(df):
            continue

        colmap = detect_mmj_columns(df)
        for idx, row in df.iterrows():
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
            cam_fps = []
            for c, p in enumerate(files):
                if not has_audio_stream(p):
                    problems.append(f"cam{c+1} no-audio")
                fps = get_avg_fps(p)
                cam_fps.append(fps)
                if fps < 30.0:
                    problems.append(f"cam{c+1} ({p}) low-fps {fps:.2f} (timelapse?)")
            if problems:
                print(f"[Row {idx}] Validation fail: {problems}; skipping.")
                continue

            # Extract audio and compute offsets/peaks
            with tempfile.TemporaryDirectory() as td:
                wavs = []
                for c, vid in enumerate(files):
                    w = os.path.join(td, f"a{c}.wav")
                    extract_audio_mono_wav(vid, w, sr=SAMPLERATE)
                    wavs.append(w)
                for c in range(4):
                    sri, yi = read_wav(wavs[c])
                    try:
                        yi_tap_end = int(row.get(f"MMJ{c+1} 3tap frame end") * sri/cam_fps[c])
                    except ValueError:
                        continue
                    yi_post = bandpass_audio(yi, sri)
                    yi_cut = cut_wav(yi_post, sri, end_idx=yi_tap_end, seconds_before=2.5)
                    templates[c].append((sri, yi_cut))

    # align each template
    for c in range(4):
        sr0, tmt0 = templates[c][0]
        for i in range(len(templates[c][1:])):
            sri, tmti = templates[c][i]
            lag, peak = normalized_xcorr_offset_and_peak(tmt0, tmti, sri, max_shift_s=50.0)
            print("peak", peak if peak > 1e-6 else 0.0, "lag", lag)
            # shift template i to match the reference
            if lag > 0.0:
                # tmti starts early
                templates[c][i] = sri, np.roll(tmti, int(lag*sri))
                templates[c][i][1][:int(lag*sri)] = 0
            else:
                # tmti starts late
                templates[c][i] = sri, np.roll(tmti, int(lag*sri))
                templates[c][i][1][len(templates[c][i][1]) - int(lag*sri):] = 0

    # remove the now useless sri
    templates = [[env[1] for env in cam] for cam in templates]
    # make sure each envelope is the same size by camera
    max_sizes = [max([len(env) for env in cam]) for cam in templates]
    for c in range(4):
        templates[c] = [np.pad(env, (max_sizes[c] - len(env), 0)) for env in templates[c]]

    mean_templates = [np.mean(cam, axis=0) for cam in templates]
    if plot:
        plot_templates(templates, mean_templates)
    return mean_templates

def plot_templates(templates, mean_templates):
    fig, ax = plt.subplots(2, 2)
    for cam_to_show in range(4):
        coord = [0 if cam_to_show in (0, 1) else 1, 0 if cam_to_show in (0, 2) else 1]
        for i, env in enumerate(templates[cam_to_show]):
            if i == 0:
                ax[coord[0], coord[1]].plot(env, alpha=0.5, color="red")
            else:
                ax[coord[0], coord[1]].plot(env, alpha=0.1)
        ax[coord[0], coord[1]].plot(mean_templates[cam_to_show], alpha=1.0, color="purple")
        ax[coord[0], coord[1]].set_title("Cam " + str(cam_to_show+1) + " Synced")
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python filter_templates.py <rootdir> [--plot] [--save]")
        sys.exit(1)
    plot = "--plot" in sys.argv[2:]
    save = "--save" in sys.argv[2:]
    get_templates(sys.argv[1], plot, not save)
