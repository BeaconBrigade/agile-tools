#!/usr/bin/env python3

"""
Robust 4-way video sync by audio correlation with sanity checks.

Usage:
  python sync_grid_robust.py <rootdir> [<max_rows>] [--no-create-mosaic] [--plot-tap-selection] [--plot-templates] [--4k-export] [--allow-missing-files] [--save-offsets]

Option summary:
- <rootdir>:            Required; Must contain:
  - 2024AgileCupMetadata_ScribeNotes_CameraInfo.xlsx   (first sheet used)
  - "MMJ 1 GoPro", "MMJ 2 GoPro", "MMJ 3 GoPro", "MMJ 4 GoPro" subfolders
- <max_rows>:           The maximum number of rows to merge. Default is no limit.
- no-create-mosaic:     Only calculate the audio match peaks without generating the
                        mosaic to test match effectiveness.
- plot-tap-selection:   Displays the convolution produced when searching for the 3taps.
                        green is the manually determined time, orange the algorithm's
                        and pink is an visual guide for how the time penalty curve
                        interacts.
- plot-templates:       Plot what the four loaded templates used for tap detection look
                        like.
- 4k-export:            Produces a mosaic with 4k resolution so each individual video
                        is in its full 1080p source resolution.
- allow-missing-files:  Rather than skipping runs with missing videos/validation errors
                        program continues excluding only the videos which had errors.
- save-offsets:         Saves the offset seconds for each camera and the common duration
                        necessary for mosaic creation to a "<sheet_name>.csv". Stores
                        whole row taken from the excel sheet including "MMJi offset_s"
                        and "cut_to_s".

The sheet should have columns like "MMJ2 Video Name" (flexible headers).
For tap detection the script needs either "templates.pkl" inside <rootdir>, or
the templates can be auto generated using frame offsets in the excel sheet. See
"filter_templates.py" for specific information.
The script:
  - auto-detects the 4 MMJ file-name columns
  - validates each row's 4 videos:
      * file exists
      * has an audio track
      * frame rate not timelapse (avg fps >= 30)
      * audio correlation with ref (MMJ1) has a clear peak and reasonable offset
  - if any check fails → skip the row
  - trims/pads each video to align by the detected offsets
  - writes a 2x2 grid mosaic to an output directory named "mosaic/<individual name>_<sheet name>"

Hardcoded parameters:
  SAMPLERATE = 22050
  GRID_SIZE = (1920, 1080)
  MAX_SHIFT_S = 50.0
  MIN_FPS = 30.0
  MIN_PEAK = 0.30  # normalized peak corr threshold (heuristic)
  CAM_FRAME_OFFSETS taken from the excel sheet # mean sync error based on visual methods from two different perspectives
"""

import os
import re
import sys
import json
import shutil
import tempfile
import subprocess
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import fftconvolve, butter, filtfilt

# ------------------ Config ------------------
SPREADSHEET_NAME = "2024AgileCupMetadata_ScribeNotes_CameraInfo.xlsx"
SAMPLERATE = 22050
GRID_SIZE = (1920, 1080)
MAX_SHIFT_S = 50.0
MIN_FPS = 30.0
MIN_PEAK = 0.30

DIR_MAP = {
    "1": "MMJ 1 GoPro",
    "2": "MMJ 2 GoPro",
    "3": "MMJ 3 GoPro",
    "4": "MMJ 4 GoPro",
}

# negative because correlation is backwards
# calculated offsets when syncing from the perspective of each cam
_CAM_FRAME_OFFSETS_1 = np.array([0, -7.5, 0.833, -2]) # cam 1 ref
_CAM_FRAME_OFFSETS_2 = np.array([6.833, 0, 7.5, 4.833]) # cam 2 ref
_CAM_FRAME_OFFSETS_3 = np.array([0, -6.667, 0, -2.333]) # cam 3 ref
_CAM_FRAME_OFFSETS_4 = np.array([3, 3.5, -3.5, 0]) # cam 4 ref
# average of the two known cameras to create the side one
CAM_FRAME_OFFSETS = [_CAM_FRAME_OFFSETS_1, _CAM_FRAME_OFFSETS_2, _CAM_FRAME_OFFSETS_3, _CAM_FRAME_OFFSETS_4]

# ------------------ Helpers ------------------
def run(cmd: List[str], check=True, capture_output=False, text=False):
    print("+", " ".join(cmd))
    return subprocess.run(cmd, check=check, capture_output=capture_output, text=text)

def ensure_ffmpeg():
    for exe in ("ffmpeg", "ffprobe"):
        if shutil.which(exe) is None:
            print(f"ERROR: '{exe}' not found on PATH.", file=sys.stderr); sys.exit(1)

def ffprobe_streams(path: str) -> dict:
    """Return ffprobe JSON for streams."""
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", path],
              capture_output=True, text=True)
    return json.loads(out.stdout)

def has_audio_stream(path: str) -> bool:
    try:
        info = ffprobe_streams(path)
        return any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    except Exception:
        return False

def get_avg_fps(path: str) -> float:
    try:
        info = ffprobe_streams(path)
        for s in info.get("streams", []):
            if s.get("codec_type") == "video":
                r = s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1"
                if r and r != "0/0":
                    num, den = r.split("/")
                    den = float(den) if float(den) != 0 else 1.0
                    return float(num) / den
    except Exception:
        pass
    return 0.0

def get_duration_seconds(video_path: str) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=noprint_wrappers=1:nokey=1", video_path],
              capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except Exception:
        return 0.0

def extract_audio_mono_wav(video_path: str, wav_path: str, sr: int = SAMPLERATE):
    run([
        "ffmpeg","-y","-i",video_path,"-vn","-ac","1","-ar",str(sr),"-acodec","pcm_s16le",wav_path
    ])

def read_wav(path: str) -> Tuple[int, np.ndarray]:
    sr, y = wavfile.read(path)
    if y.ndim > 1: y = y[:,0]
    if y.dtype != np.float32:
        y = y.astype(np.float32) / (np.iinfo(np.int16).max + 1.0)
    return sr, y

def bandpass_audio(ref: np.ndarray, sr: int) -> np.ndarray:
    """ Apply bandpass filter between 500 and 3000 Hz. """
    lowcut = 500
    highcut = 3000
    max_freq = 0.5 * sr
    low = lowcut/max_freq
    high = highcut/max_freq
    # bandpass
    b, a = butter(4, [low, high], btype='band') # pyright: ignore
    after = filtfilt(b, a, ref)
    return after

def envelope_audio(ref: np.ndarray, sr: int) -> np.ndarray:
    """ Rectify and then lowpass audio (10 Hz) to get envelope. """
    env = np.abs(ref)
    max_freq = 0.5 * sr
    # low pass to get envelope
    b, a = butter(4, 10/max_freq, btype='low') # pyright: ignore
    after = filtfilt(b, a, env)
    return after

def cut_wav(ref: np.ndarray, sr: int, end_idx: int, seconds_before: float) -> np.ndarray:
    """Keep last seconds_before of track"""
    cut = ref[:end_idx]
    cut[end_idx-int(sr*seconds_before)] = 0
    return cut

def normalized_xcorr_offset_and_peak(ref: np.ndarray, tgt: np.ndarray, sr: int, max_shift_s: float) -> Tuple[float, float]:
    """Return (lag_seconds, peak_norm) where negative lag means tgt starts later than ref."""
    ref_z = ref - np.mean(ref); ref_z = ref_z / (np.std(ref_z)+1e-8)
    tgt_z = tgt - np.mean(tgt); tgt_z = tgt_z / (np.std(tgt_z)+1e-8)
    corr = fftconvolve(tgt_z[::-1], ref_z, mode="full")
    lags = np.arange(-len(tgt_z)+1, len(ref_z))
    max_shift = int(max_shift_s * sr)
    mask = (lags >= -max_shift) & (lags <= max_shift)
    corr_masked = corr[mask]; lags_masked = lags[mask]
    best_idx = int(np.argmax(corr_masked))
    best_lag = int(lags_masked[best_idx])
    # Normalize the peak by overlap length to roughly get a correlation coefficient-like value
    overlap = min(len(ref_z), len(tgt_z))
    peak_norm = float(corr_masked[best_idx]) / max(1.0, overlap)
    return best_lag / float(sr), peak_norm

def plot_correlations(corr, lags, row, cam, window_size = 2000):
    plt.figure(figsize=(10, 5))
    best_idx = np.argmax(corr)
    markerline, stemlines, _ = plt.stem(lags[best_idx-window_size:best_idx+window_size], corr[best_idx-window_size:best_idx+window_size])

    plt.setp(markerline, 'marker', 'o', 'color', 'b')
    plt.setp(stemlines, 'color', 'b', 'linewidth', 1.5)
    plt.axhline(0, color='black', linestyle='--', linewidth=1)  # Zero line

    plt.title("Cross-Correlation Correlogram Row " + str(row) + " Cam: " + str(cam))
    plt.xlabel("Lags")
    plt.ylabel("Correlation Coefficient")
    plt.grid(True, alpha=0.3)

    plt.show()

def make_sync_cut(video_in: str, video_out: str, offset_s: float, cut_to_s: float, scale_w: int, scale_h: int):
    vf_parts = []; af_parts = []
    if offset_s > 1e-4:
        vf_parts.append(f"tpad=start_duration={offset_s}")
        af_parts.append(f"adelay={int(offset_s*1000)}|{int(offset_s*1000)}"); af_parts.append("apad")
    elif offset_s < -1e-4:
        start = abs(offset_s)
        vf_parts.append(f"trim=start={start},setpts=PTS-STARTPTS")
        af_parts.append(f"atrim=start={start},asetpts=PTS-STARTPTS")
    vf_parts.append(f"scale=w={scale_w}:h={scale_h}:force_original_aspect_ratio=decrease")
    vf_parts.append(f"pad=w={scale_w}:h={scale_h}:x=(ow-iw)/2:y=(oh-ih)/2:color=black")
    vf_parts.append(f"trim=end={cut_to_s},setpts=PTS-STARTPTS")
    af_parts.append(f"atrim=end={cut_to_s},asetpts=PTS-STARTPTS")
    vf = ",".join(vf_parts); af = ",".join(af_parts)
    run([
        "ffmpeg","-y","-i",video_in,
        "-filter_complex", f"[0:v]{vf}[v];[0:a]{af}[a]",
        "-map","[v]","-map","[a]",
        "-c:v","h264","-crf","18","-preset","veryfast",
        "-c:a","aac","-b:a","128k",
        video_out
    ])

def make_grid(videos: List[str | None], out_path: str, grid_size: Tuple[int, int], cut_to_s: float, take_audio_from: int = 1, mute: bool = False):
    tile = grid_size[0] // 2, grid_size[1] // 2
    inputs = []; scale_parts = []; maps = []
    for i, p in enumerate(videos):
        if p is None:
            inputs += ["-f", "lavfi", "-i", f"color=c=black:s={tile[0]}x{tile[1]}:d={cut_to_s}"]
        else:
            inputs += ["-i", p]
        scale_parts.append(f"[{i}:v]scale={tile[0]}:{tile[1]}:force_original_aspect_ratio=decrease,pad={tile[0]}:{tile[1]}:(ow-iw)/2:(oh-ih)/2:black[v{i}]")
        maps.append(f"[v{i}]")
    xstack = f"{''.join(maps)}xstack=inputs=4:layout=0_0|{tile[0]}_0|0_{tile[1]}|{tile[0]}_{tile[1]}[vout]"
    if mute:
        audio = "anullsrc=r=44100:cl=mono,atrim=0,setpts=PTS-STARTPTS[aout]"
    else:
        # combine all audio tracks
        if take_audio_from == -1:
            included = [f"[{i}:a]" for i, p in enumerate(videos) if p is not None]
            audio = f"{''.join(included)}amix={len(included)}[aout]"
        else:
            # default cam is 1 since it's closest to the start
            audio = f"[{take_audio_from}:a]anull[aout]"
    fc = ";".join(scale_parts + [xstack, audio])
    run(["ffmpeg","-y"] + inputs + [
        "-filter_complex", fc,
        "-map","[vout]","-map","[aout]",
        "-c:v","h264","-crf","18","-preset","veryfast",
        "-c:a","aac","-b:a","128k",
        out_path
    ])

def detect_mmj_columns(df: pd.DataFrame):
    colmap = {}
    for col in df.columns:
        s = str(col).lower()
        m = re.search(r"\bmmj\s*([1-4])\b", s)
        if m and m.group(1) not in colmap:
            colmap[m.group(1)] = col
    missing = [k for k in ["1","2","3","4"] if k not in colmap]
    if missing:
        raise ValueError(f"Missing MMJ columns for: {missing}. Found: {colmap}")
    return colmap

def detect_name_column(df: pd.DataFrame):
    for col in df.columns:
        s = str(col).lower()
        if re.search(r"\b(individual|dog|name)\b", s):
            return col
    # fallback if exists
    return "Name" if "Name" in df.columns else None

def sanitize_for_path(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")

def get_files_and_verify(root_dir: str, colmap, row, idx) -> tuple[list[str | None],list[float | None]]:
    """ Checks for any problems with a run. Returns list of file names with None in place of files with some error. """
    files = []
    problems = []
    cam_fps = []
    for i, cam in enumerate(["1","2","3","4"]):
        # Retrieve file name
        fname = str(row.get(colmap[cam], "")).strip() + ".MP4"
        if not fname or fname.lower() == "nan":
            problems.append(f"missing filename for MMJ{cam}")
            files.append(None)
            continue
        else:
            p = os.path.join(root_dir, DIR_MAP[cam], fname)
            files.append(p)
        # Quick file existence check
        if not os.path.exists(p):
            problems.append(f"cam{i+1} file not found")
            files[i] = None
            continue
        if not has_audio_stream(p):
            problems.append(f"cam{i+1} no-audio")
            files[i] = None
        fps = get_avg_fps(p)
        cam_fps.append(fps)
        if fps < 30.0:
            problems.append(f"cam{i+1} ({p}) low-fps {fps:.2f} (timelapse)")
            files[i] = None
    if problems:
        print(f"[Row {idx}] errors: {problems}")
    return files, cam_fps

# ------------------ Main ------------------
def main(root_dir: str, max_rows: int = -1, plot_taps: bool = False, plot_templates: bool = False, no_create_mosaic: bool = False, allow_missing: bool = False, save_offsets: bool = False):
    ensure_ffmpeg()
    from filter_templates import get_templates, time_scored_normalized_matched_filter
    templates = get_templates(root_dir)
    if plot_templates:
        fig, ((ax0, ax1), (ax2, ax3)) = plt.subplots(2, 2)
        plt.suptitle("3 Tap Templates")
        ax = [ax0, ax1, ax2, ax3]
        for i, (tmt, ax) in enumerate(zip(templates, ax)):
            ax.plot(tmt)
            ax.set_title(f"Cam {i+1}")
        plt.show()

    # Load workbook (first sheet name for suffix)
    xls = pd.ExcelFile(os.path.join(root_dir, SPREADSHEET_NAME), engine="openpyxl")
    sheet_name = xls.sheet_names[0]
    df = pd.read_excel(xls, sheet_name=sheet_name)

    colmap = detect_mmj_columns(df)  # {"1": "...", ...}
    name_col = detect_name_column(df)
    count = 0
    for idx, row in df.iterrows():
        if plot_taps:
            fig, ((ax0, ax1), (ax2, ax3)) = plt.subplots(2, 2)
            plt.suptitle("Row " + str(idx) + ": " + row['Handler'])
            ax = [ax0, ax1, ax2, ax3]
        else:
            ax = [None] * 4

        if count == max_rows:
            print(f"Completed {count} rows; terminating")
            break
        count += 1

        files, cam_fps = get_files_and_verify(root_dir, colmap, row, idx)
        if not allow_missing and (None in files or None in cam_fps):
            print(f"[Row {idx}] skipping due to previous errors.")
            continue
        if len([f for f in files if f is not None]) == 0:
            print(f"[Row {idx}] skipping since no valid file.")
            continue

        # Extract audio and compute offsets/peaks
        with tempfile.TemporaryDirectory() as td:
            wavs = []
            for i, vid in enumerate(files):
                if vid is None:
                    wavs.append(None)
                    continue
                w = os.path.join(td, f"a{i}.wav")
                extract_audio_mono_wav(vid, w, sr=SAMPLERATE)
                wavs.append(w)
            ref_idx = next(i for i, val in enumerate(wavs) if val is not None)
            sr0, y0 = read_wav(wavs[ref_idx])
            y0_no_envelope = bandpass_audio(y0, sr0)
            y0_process = envelope_audio(y0_no_envelope, sr0)
            # find when tap tap tap is said using the template
            tap_lag_s, tap_peak = time_scored_normalized_matched_filter(y0_no_envelope, templates[ref_idx], sr0, ax[ref_idx])
            print(f"[Row {idx}][TAPDEBUG] tap_peak{ref_idx+1}", tap_peak, "seconds", tap_lag_s)
            y0_tap_end = int((tap_lag_s + 0.25) * sr0)
            if ax[ref_idx] is not None:
                ax[ref_idx].axvline((y0_tap_end - len(templates[ref_idx])) / sr0, color='orange', alpha=0.5)
                ax[ref_idx].set_title(f"Cam {ref_idx+1}")
            try:
                y0_tap_end_old = int((row.get(f"MMJ{ref_idx+1} 3tap frame end")) * sr0/cam_fps[ref_idx])
                print(f"[Row {idx}][TAPDEBUG] tap end{ref_idx+1} compute ratio: {y0_tap_end/y0_tap_end_old:.3f}")
                print(f"[Row {idx}][TAPDEBUG] \tcompute:", y0_tap_end)
                print(f"[Row {idx}][TAPDEBUG] \told:\t", y0_tap_end_old)
                if ax[ref_idx] is not None:
                    ax[ref_idx].axvline((y0_tap_end_old - len(templates[ref_idx]))/sr0, color='green', alpha=0.5)
            except:
                pass
            y0_process = cut_wav(y0_process, sr0, end_idx=y0_tap_end, seconds_before=3.0)
            offsets = [0.0] * (ref_idx+1); peaks = [1.0] * (ref_idx+1)
            for i in range(ref_idx+1, 4):
                if wavs[i] is None:
                    offsets.append(0.0)
                    peaks.append(1.0)
                    continue
                sri, yi = read_wav(wavs[i])
                if sri != sr0:
                    print(f"[Row {idx}] WAV SR mismatch; skipping.")
                    offsets = []; break
                yi_no_envelope = bandpass_audio(yi, sri)
                yi_process = envelope_audio(yi_no_envelope, sri)
                # find when tap tap tap is said using the template
                tap_lag_s, tap_peak = time_scored_normalized_matched_filter(yi_no_envelope, templates[i], sri, ax[i])
                print(f"[Row {idx}][TAPDEBUG] tap_peak{i+1}", tap_peak, "seconds", tap_lag_s)
                yi_tap_end = int((tap_lag_s + 0.25) * sri)
                if ax[i] is not None:
                    ax[i].axvline((yi_tap_end - len(templates[i])) / sri, color='orange', alpha=0.5)
                    ax[i].set_title("Cam " + str(i+1))
                try:
                    yi_tap_end_old = int((row.get(f"MMJ{i+1} 3tap frame end")) * sri/cam_fps[i])
                    print(f"[Row {idx}][TAPDEBUG] tap end{i+1} compute ratio: {yi_tap_end/yi_tap_end_old:.3f}")
                    print(f"[Row {idx}][TAPDEBUG] \tcompute:", yi_tap_end)
                    print(f"[Row {idx}][TAPDEBUG] \told:\t", yi_tap_end_old)
                    if ax[i] is not None:
                        ax[i].axvline((yi_tap_end_old - len(templates[i]))/sri, color='green', alpha=0.5)
                except:
                    pass
                yi_process = cut_wav(yi_process, sri, end_idx=yi_tap_end, seconds_before=3.0)
                lag, peak = normalized_xcorr_offset_and_peak(y0_process, yi_process, sr0, MAX_SHIFT_S)
                # offset best lag by the systematic error
                offsets.append(lag + CAM_FRAME_OFFSETS[ref_idx][i] / cam_fps[i]); peaks.append(peak)
            if plot_taps:
                plt.show()
            if not offsets:
                continue
            # Check peak quality and offset reasonableness
            if any(abs(o) > MAX_SHIFT_S for o in offsets):
                print(f"[Row {idx}] Offset exceeds {MAX_SHIFT_S}s: {offsets}; skipping.")
                continue
            if any(p < MIN_PEAK for p in peaks[ref_idx+1:]):  # ignore ref peak
                print(f"[Row {idx}] Weak audio match (peaks {peaks}); skipping.")
                continue
            else:
                print(f"[Row {idx}] Strong audio match (peaks {peaks}).")

            # Compute aligned common duration
            durs = [float('inf') if v is None else get_duration_seconds(v) for v in files]
            starts = [max(0.0, -o) for o in offsets]
            aligned_durs = [dur - starts[i] for i, dur in enumerate(durs)]
            common_dur = max(0.1, min(aligned_durs))

            if save_offsets:
                # Save offsets in the row
                df.at[idx, 'cut_to_s'] = common_dur
                df.at[idx, 'MMJ1 offset_s'] = offsets[0]
                df.at[idx, 'MMJ2 offset_s'] = offsets[1]
                df.at[idx, 'MMJ3 offset_s'] = offsets[2]
                df.at[idx, 'MMJ4 offset_s'] = offsets[3]

            if no_create_mosaic:
                print(f"[Row {idx}] Skipping mosaic creation.")
                continue

            # Prepare per-video trimmed/padded
            tile = GRID_SIZE[0] // 2, GRID_SIZE[1] // 2
            prepped = []
            for i, vid in enumerate(files):
                if vid is None:
                    prepped.append(None)
                    continue
                outv = os.path.join(td, f"prep{i}.mp4")
                make_sync_cut(vid, outv, offset_s=offsets[i], cut_to_s=common_dur, scale_w=tile[0], scale_h=tile[1])
                prepped.append(outv)

            # Output dir: "<individual name>_<sheet name>"
            indiv_val = str(row.get(name_col, "unknown")) if name_col else "unknown"
            out_dir_name = f"{sanitize_for_path(indiv_val)}_{sanitize_for_path(sheet_name)}"
            out_dir = os.path.join(root_dir, "mosaic", out_dir_name)
            os.makedirs(out_dir, exist_ok=True)

            out_path = os.path.join(out_dir, f"row{idx:03d}_synced_grid.mp4")
            make_grid(prepped, out_path, grid_size=GRID_SIZE, cut_to_s=common_dur, take_audio_from=ref_idx, mute=False)
            print(f"[Row {idx}] OK → {out_path}")

    if save_offsets:
        path = os.path.join(root_dir, f"{sheet_name}_offsets.csv")
        print(f"Saving offsets to {path}")
        df.to_csv(path, index=False)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python sync_grid_robust.py <rootdir> [<max_rows>] [--no-create-mosaic] [--plot-tap-selection] [--plot-templates] [--4k-export] [--allow-missing-files]")
        sys.exit(1)
    if len(sys.argv) > 2:
        try:
            max_rows = int(sys.argv[2])
        except ValueError:
            max_rows = -1
    else:
        max_rows = -1
    no_create_mosaic = "--no-create-mosaic" in sys.argv[2:]
    plot_taps_opt = "--plot-tap-selection" in sys.argv[2:]
    plot_templates_opt = "--plot-templates" in sys.argv[2:]
    allow_missing_opt = "--allow-missing-files" in sys.argv[2:]
    save_offsets_opt = "--save-offsets" in sys.argv[2:]
    if "--4k-export" in sys.argv[2:]:
        GRID_SIZE = (3840, 2160)
    main(sys.argv[1], max_rows, plot_taps_opt, plot_templates_opt, no_create_mosaic, allow_missing_opt, save_offsets_opt)
