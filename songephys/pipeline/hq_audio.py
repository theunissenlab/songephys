"""High-rate song audio recorded by FeedbackPlease, aligned to the Intan clock and added to the NWB

FeedbackPlease records the microphone at its own rate (e.g. 100 kHz) on its own clock, alongside the
Intan recording. It saves one WAV per song (song-triggered, with a pre-roll) and logs, on its own
sample clock, the first sample of every file (``*_session_songs.csv``) and every "song on"
(``*_session_events.csv``). Each "song on" also raises the Song line on the Intan digital input. So:

1. Every "song on" is matched to a rising edge of the Intan Song line (the wall clock only gives the
   first guess: the PC and Intan clocks disagree by ~1 s), and a line is fitted from the
   FeedbackPlease sample clock to the Intan sample clock (this also absorbs the few ppm drift).
2. Each WAV is placed on a grid at the FeedbackPlease rate in Intan time (``audio_hq``,
   starting_time 0 = the Intan recording start, like every other series in the site NWB). The
   gaps between files are never written: HDF5 does not store unwritten chunks, so the series
   costs about the size of the audio itself and reads back as zeros between files.
3. ``intervals/audio_hq_files`` lists the files (where each one is, the Song TTL it was matched
   to and the fit residual), each row referencing its stretch of ``audio_hq``.
4. Optionally, a soundsep segmentation of those WAVs (a project written by FeedbackPlease's
   'Make soundsep project', with its feedbackplease_files.csv) becomes ``intervals/audio_hq_segments``
   in Intan time, with the soundsep tags as interval tags.

Site config (all optional)::

    hq_audio:
      audio_dir: <folder with the FeedbackPlease session CSVs and WAVs>   # default <recording>/Audio
      soundsep_dir: <soundsep project of those WAVs>                    # default <recording>/soundsep if present
      song_channel: Song                                                # digital channel name or bit
"""
import configparser
import glob
import json
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

SONG_PRE_ROLL_TOLERANCE_S = 0.01


# ---------------------------------------------------------------------------
# FeedbackPlease logs
# ---------------------------------------------------------------------------

def read_feedbackplease_sessions(audio_dir):
    """Every FeedbackPlease session in audio_dir that recorded songs

    Returns a list of dicts: name, rate (Hz), songs (DataFrame from *_session_songs.csv, with a
    'path' column: the WAV on disk, found by name next to the CSV or in the day folder it lists),
    song_on (FeedbackPlease samples of every 'song on'), wall0 (datetime of FeedbackPlease sample 0).
    """
    sessions = []
    for songs_csv in sorted(glob.glob(os.path.join(audio_dir, "**", "*_session_songs.csv"), recursive=True)):
        base = songs_csv[:-len("_songs.csv")]
        songs = pd.read_csv(songs_csv)
        if len(songs) == 0:
            continue
        rate = None
        ini = base + "_settings.ini"
        if os.path.exists(ini):
            m = re.search(r"^\s*hw\.sample_rate\s*=\s*([0-9.eE+]+)", open(ini).read(), re.M)
            if m:
                rate = float(m.group(1))
        if rate is None:  # start_s = start_sample / rate
            ok = songs.start_s > 0
            rate = float(np.round(np.median(songs.start_sample[ok] / songs.start_s[ok])))
        events = pd.read_csv(base + "_events.csv")
        song_on = events.loc[events["event"] == "song on", "sample"].to_numpy(np.int64)
        here = os.path.dirname(songs_csv)
        paths = []
        for f in songs["file"]:
            cands = [os.path.join(here, f.replace("/", os.sep)), os.path.join(here, os.path.basename(f))]
            paths.append(next((c for c in cands if os.path.exists(c)), None))
        songs["path"] = paths
        t0 = datetime.strptime(songs.start_time.iloc[0], "%Y-%m-%d %H:%M:%S.%f")
        wall0 = t0 - timedelta(seconds=float(songs.start_sample.iloc[0]) / rate)
        sessions.append(dict(name=os.path.basename(base), rate=rate, songs=songs, song_on=song_on, wall0=wall0,
                             events=events))
    return sessions


# ---------------------------------------------------------------------------
# Clock fit
# ---------------------------------------------------------------------------

def _nearest(sorted_vals, x):
    j = np.clip(np.searchsorted(sorted_vals, x), 1, max(1, len(sorted_vals) - 1))
    lo, hi = sorted_vals[j - 1], sorted_vals[np.minimum(j, len(sorted_vals) - 1)]
    return np.where(np.abs(hi - x) < np.abs(lo - x), hi, lo)


def fit_clock(fp_samples, fp_rate, guess_offset_s, edges, intan_fs, window_s=1.5, max_resid_ms=5.0):
    """Fit intan_sample = a * fp_sample + b from events that raise an Intan line

    fp_samples : FeedbackPlease samples of the events (e.g. every 'song on')
    guess_offset_s : Intan time of FeedbackPlease sample 0 from the wall clocks (only a first guess)
    edges : sorted Intan rising edges of the line

    The offset is refined from the wall-clock guess by the median distance to the nearest edges
    within window_s, then a line is fitted and refitted without outliers. Returns
    (a, b, matched, residual_ms): matched is True where an event has an edge within max_resid_ms
    of the fit.
    """
    fp_samples = np.asarray(fp_samples, np.int64)
    edges = np.asarray(edges, np.int64)
    if len(fp_samples) < 2 or len(edges) < 2:
        raise ValueError("Need at least two events and two Intan edges to fit the clocks")
    pred = (guess_offset_s + fp_samples / fp_rate) * intan_fs
    near = _nearest(edges, pred)
    d = (near - pred) / intan_fs
    ok = np.abs(d) < window_s
    if ok.sum() < 2:
        raise ValueError("No Intan edges within %.1f s of the wall-clock guess" % window_s)
    shift = np.median(d[ok])
    pred = pred + shift * intan_fs
    near = _nearest(edges, pred)
    ok = np.abs(near - pred) < 0.05 * intan_fs
    x, y = fp_samples[ok].astype(float), near[ok].astype(float)
    a, b = intan_fs / fp_rate, float(np.median(y - x * intan_fs / fp_rate))
    for _ in range(4):
        a, b = np.polyfit(x, y, 1)
        r = y - (a * x + b)
        keep = np.abs(r) < max(max_resid_ms * 1e-3 * intan_fs, 5 * np.median(np.abs(r)))
        if keep.all():
            break
        x, y = x[keep], y[keep]
    pred = a * fp_samples + b
    resid_ms = (_nearest(edges, pred) - pred) / intan_fs * 1e3
    return float(a), float(b), np.abs(resid_ms) < max_resid_ms, resid_ms


def align_sessions(sessions, edges, intan_fs, intan_start, n_intan_samples):
    """Fit each session's clock and place every WAV in Intan time

    Returns (files DataFrame, fits list). files has: session, file, path, frames, fp_start_sample,
    start_time (s, Intan time of the first sample), stop_time, song_ttl_time (the Intan Song edge of
    the file's first 'song on'), residual_ms (that edge minus the fit), in_recording.
    """
    rows, fits = [], []
    for s in sessions:
        guess = (s["wall0"] - intan_start).total_seconds()
        a, b, matched, resid = fit_clock(s["song_on"], s["rate"], guess, edges, intan_fs)
        drift_ppm = (a * s["rate"] / intan_fs - 1) * 1e6
        fits.append(dict(session=s["name"], rate=s["rate"], a=a, b=b, drift_ppm=drift_ppm,
                         n_song_on=len(s["song_on"]), n_matched=int(matched.sum()),
                         resid_ms_p5=float(np.percentile(resid[matched], 5)) if matched.any() else np.nan,
                         resid_ms_p95=float(np.percentile(resid[matched], 95)) if matched.any() else np.nan))
        for _, f in s["songs"].iterrows():
            start = int(f.start_sample)
            frames = int(f.end_sample) - start
            j = np.searchsorted(s["song_on"], start)
            on = s["song_on"][j] if j < len(s["song_on"]) else None
            pre = (on - start) / s["rate"] if on is not None else np.nan
            t0 = (a * start + b) / intan_fs
            # the file spans 'frames' FeedbackPlease samples = frames * a Intan samples
            t1 = (a * (start + frames) + b) / intan_fs
            ttl_t, res = np.nan, np.nan
            if on is not None and abs(pre - float(f.pre_roll_s)) < SONG_PRE_ROLL_TOLERANCE_S:
                p = a * on + b
                e = _nearest(edges, np.array([p]))[0]
                ttl_t, res = e / intan_fs, (e - p) / intan_fs * 1e3
            rows.append(dict(session=s["name"], file=os.path.basename(f.file), path=f.path, frames=frames,
                             fp_start_sample=start, start_time=t0, stop_time=t1, song_ttl_time=ttl_t,
                             residual_ms=res, in_recording=bool(t0 >= 0 and t1 <= n_intan_samples / intan_fs)))
    return pd.DataFrame(rows), fits


def mic_lags(files, read_mic, intan_fs, rate, read_wav=None, search_ms=20.0, band=(500.0, 8000.0)):
    """Lag of each placed WAV against the Intan recording of the same microphone (independent of TTLs)

    read_mic(a, b) -> Intan microphone samples [a, b). The WAV is resampled to the Intan rate, both are
    band-passed, and the cross-correlation peak within +-search_ms gives the lag (sub-sample).
    Returns (lag_ms, r): lag_ms < 0 means the sound is earlier in the Intan mic than where the WAV was
    placed (the WAV is placed late by -lag_ms); r is the normalized correlation at the peak.
    """
    from fractions import Fraction
    from scipy import signal
    import soundfile as sf

    read_wav = read_wav or (lambda p: sf.read(p, dtype="float32", always_2d=True)[0][:, 0])
    frac = Fraction(int(round(intan_fs)), int(round(rate))).limit_denominator(1000)
    sos = signal.butter(4, [band[0], min(band[1], 0.45 * intan_fs)], "bandpass", fs=intan_fs, output="sos")
    m_pad = int(round(search_ms * 1e-3 * intan_fs))
    lag, r = np.full(len(files), np.nan), np.full(len(files), np.nan)
    for i, (_, f) in enumerate(files.iterrows()):
        if not f.in_recording or not isinstance(f.path, str):
            continue
        w = signal.resample_poly(read_wav(f.path).astype(np.float64), frac.numerator, frac.denominator)
        a = int(round(f.start_time * intan_fs))
        if a - m_pad < 0:
            continue
        m = np.asarray(read_mic(a - m_pad, a + len(w) + m_pad), dtype=np.float64)
        if len(m) < len(w) + 2 * m_pad:
            continue
        m = signal.sosfiltfilt(sos, m - m.mean())
        h = signal.sosfiltfilt(sos, w)
        c = np.abs(signal.correlate(m, h, mode="valid"))  # index m_pad = lag 0
        k = int(np.argmax(c))
        kk = float(k)
        if 0 < k < len(c) - 1:
            y0, y1, y2 = c[k - 1:k + 2]
            den = y0 - 2 * y1 + y2
            if den != 0:
                kk = k + 0.5 * (y0 - y2) / den
        lag[i] = (kk - m_pad) / intan_fs * 1e3
        r[i] = c[k] / (np.linalg.norm(h) * np.linalg.norm(m[k:k + len(h)]) + 1e-12)
    return lag, r


def apply_mic_correction(files, lag_ms, r, min_r=0.3, min_files=5, max_spread_ms=1.0):
    """Shift every file by the median microphone lag (a constant TTL output latency)

    Only when at least min_files have a clear peak (r > min_r) and their lags agree (5-95% range
    under max_spread_ms); otherwise the TTL-based placement is kept. Returns (files, shift_ms) with
    start/stop moved and mic_lag_ms = each file's remaining lag.
    """
    files = files.copy()
    good = np.isfinite(lag_ms) & (r > min_r)
    shift = 0.0
    if good.sum() >= min_files:
        p5, p95 = np.percentile(lag_ms[good], [5, 95])
        if p95 - p5 < max_spread_ms:
            shift = float(np.median(lag_ms[good]))
    files["start_time"] += shift / 1e3
    files["stop_time"] += shift / 1e3
    files["mic_lag_ms"] = lag_ms - shift
    files["mic_r"] = r
    return files, shift


# ---------------------------------------------------------------------------
# soundsep segments
# ---------------------------------------------------------------------------

def soundsep_file_layout(soundsep_dir):
    """Where each WAV sits in a plain soundsep project (one made in soundsep itself, pointing at a
    folder of WAVs, with no feedbackplease_files.csv): soundsep loads the audio files of
    audio_directory in sorted path order, one block per file (block_keys null), back to back.
    Returns the feedbackplease_files.csv columns: AudioFile, OriginalPath, Frames, SampleRate, StartIndex.
    """
    import glob
    import yaml
    import soundfile as sf
    cfg = yaml.safe_load(open(os.path.join(soundsep_dir, "soundsep.yaml")))
    if cfg.get("block_keys") or cfg.get("channel_keys"):
        raise ValueError("%s groups files into blocks/channels (block_keys/channel_keys); only one file per "
                         "block is supported" % soundsep_dir)
    audio = cfg["audio_directory"]
    if not os.path.isabs(audio):
        audio = os.path.join(soundsep_dir, audio)
    pat = "**" if cfg.get("recursive_search") else "*"
    paths = sorted(glob.glob(os.path.join(audio, pat), recursive=bool(cfg.get("recursive_search"))))
    paths = [p for p in paths if os.path.splitext(p)[1].lower() in (".wav", ".nwb", ".dat")]
    if any(not p.lower().endswith(".wav") for p in paths):
        raise ValueError("%s has non-WAV audio files; can't lay out the project" % audio)
    if not paths:
        raise ValueError("no WAVs in %s" % audio)
    rows, start = [], 0
    for p in sorted(paths, key=lambda p: os.path.relpath(p, audio)):
        info = sf.info(p)
        rows.append(dict(AudioFile=os.path.basename(p), OriginalPath=p, Frames=info.frames,
                         SampleRate=info.samplerate, StartIndex=start))
        start += info.frames
    return pd.DataFrame(rows)


def read_soundsep_segments(soundsep_dir):
    """Segments of a soundsep project of FeedbackPlease WAVs, per original WAV: one made by
    FeedbackPlease ('Make soundsep project', with feedbackplease_files.csv), or one made in soundsep
    on the folder of WAVs (see soundsep_file_layout).

    Returns a DataFrame: segment_id, file (original WAV name), start_frame, stop_frame (within that
    file), tags (list of str), source (soundsep source name), channel.
    """
    fp_csv = os.path.join(soundsep_dir, "feedbackplease_files.csv")
    files = pd.read_csv(fp_csv) if os.path.exists(fp_csv) else soundsep_file_layout(soundsep_dir)
    seg = pd.read_csv(os.path.join(soundsep_dir, "_appdata", "save", "segments.csv"),
                      converters={"Tags": str, "Coords": str})
    files = files.sort_values("StartIndex").reset_index(drop=True)
    starts = files.StartIndex.to_numpy(np.int64)
    out = []
    for _, r in seg.iterrows():
        a, b = int(r.StartIndex), int(r.StopIndex)
        i = int(np.searchsorted(starts, a, side="right") - 1)
        if i < 0:
            continue
        f = files.iloc[i]
        a0 = a - int(f.StartIndex)
        b0 = min(b - int(f.StartIndex), int(f.Frames))  # a segment can't run into the next file
        if b0 <= a0:
            continue
        try:
            tags = sorted(json.loads(r.Tags)) if isinstance(r.Tags, str) and r.Tags else []
        except ValueError:
            tags = []
        out.append(dict(segment_id=int(r.SegmentID), file=os.path.basename(str(f.OriginalPath)),
                        start_frame=a0, stop_frame=b0, tags=[str(t) for t in tags],
                        source=str(r.get("SourceName", "")), channel=int(r.get("SourceChannel", 0))))
    return pd.DataFrame(out, columns=["segment_id", "file", "start_frame", "stop_frame", "tags", "source", "channel"])


def default_recording_dir(site_config, project_config):
    """<DATADIR>/<EXPERIMENT_NAME>/<recording folder of the first .rhd in the filelist>"""
    rhd = [f for f in site_config["filelist"] if f.endswith(".rhd")]
    if not rhd:
        raise ValueError("No .rhd file in the site filelist")
    return os.path.join(project_config["DATADIR"], project_config["EXPERIMENT_NAME"], os.path.dirname(rhd[0]))


# ---------------------------------------------------------------------------
# NWB
# ---------------------------------------------------------------------------

def write_soundsep_view(nwb_path, intervals, source_name="Mic", source_channel=1, name="soundsep_segments"):
    """The segments in soundsep's own NWB format, so soundsep's 'Open NWB file...' shows them

    soundsep opens acquisition/audio (the Intan audio) and reads intervals/soundsep_segments
    (start/stop in seconds, source name/channel, JSON tags and coords; written with h5py exactly as
    soundsep.core.models.NWBFile.write_soundsep_segments does). source_channel is the channel of
    acquisition/audio to show them on (the Intan microphone). Never replaces an existing table
    (soundsep keeps its own edits there): returns False if one is already present.
    intervals : iterable of (start_s, stop_s, segment_id, tags)
    """
    import h5py
    rows = list(intervals)
    with h5py.File(nwb_path, "a") as f:
        grp = f.require_group("intervals")
        if name in grp:
            return False
        g = grp.create_group(name)
        cols = {
            "start_time": (np.array([r[0] for r in rows], np.float64), "Start time of segment in seconds"),
            "stop_time": (np.array([r[1] for r in rows], np.float64), "Stop time of segment in seconds"),
            "source_name": (np.array([source_name.encode()] * len(rows), "S256"), "Name of the audio source"),
            "source_channel": (np.full(len(rows), source_channel, np.int32), "Channel index of the audio source"),
            "tags": (np.array([json.dumps(sorted(r[3])).encode() for r in rows], "S1024"), "JSON-encoded list of tags"),
            "coords": (np.array([b"null"] * len(rows), "S1024"), "JSON-encoded coordinates array"),
        }
        ids = g.create_dataset("id", data=np.array([r[2] for r in rows], np.int64))
        ids.attrs["neurodata_type"] = "ElementIdentifiers"
        ids.attrs["namespace"] = "hdmf-common"
        for k, (v, desc) in cols.items():
            ds = g.create_dataset(k, data=v)
            ds.attrs["neurodata_type"] = "VectorData"
            ds.attrs["namespace"] = "hdmf-common"
            ds.attrs["description"] = desc
        g.attrs["neurodata_type"] = "TimeIntervals"
        g.attrs["namespace"] = "core"
        g.attrs["description"] = "Soundsep segmentation intervals"
        g.attrs["colnames"] = np.array(list(cols), dtype=object)
    return True


def _place_segments(segments, file_names, grid0, frames, n_grid, rate):
    """Segments (from read_soundsep_segments) as grid sample ranges: [a, b, segment row, tags, file order],
    in time order, and the number of pre-roll duplicates dropped. file_names/grid0/frames: the WAVs
    in time order, where each starts on the grid and its length."""
    where = {f: (int(g), int(fr)) for f, g, fr in zip(file_names, grid0, frames)}
    # where each file's own (not repeated) audio starts: after the previous file's end
    order = {f: k for k, f in enumerate(file_names)}
    own_from, end = {}, 0
    for f, g, fr in zip(file_names, grid0, frames):
        own_from[f] = max(int(g), end)
        end = max(end, int(g) + int(fr))
    rows = []
    for _, s in segments.iterrows():
        if s.file not in where:
            continue
        g, fr = where[s.file]
        a, b = g + int(s.start_frame), g + min(int(s.stop_frame), fr)
        if b > a and b <= n_grid:
            rows.append([a, b, s, set(s.tags), order[s.file]])
    rows.sort(key=lambda r: (r[0], r[4]))  # in time order
    # A syllable in a file's repeated pre-roll was usually segmented in the previous file too:
    # keep the earlier copy (with the tags of both) and drop the later one.
    tol = int(round(0.002 * rate))
    kept, n_dup = [], 0
    for r in rows:
        a, b, s, tags, fi = r
        if a < own_from[s.file]:
            twin = next((k for k in reversed(kept[-50:]) if k[4] < fi and abs(k[0] - a) <= tol), None)
            if twin is not None:
                twin[3] |= tags
                n_dup += 1
                continue
        kept.append(r)
    if not kept:
        raise ValueError("None of the %d soundsep segments are in the WAVs being written (does the soundsep "
                         "project belong to these files?)" % len(segments))
    return kept, n_dup


def _segments_table(kept, n_dup, rate, ts, refs, series_name, files_table, segments_table):
    from pynwb.base import TimeSeriesReference
    from pynwb.epoch import TimeIntervals
    desc = ("soundsep segments of the FeedbackPlease WAVs, on the timeline of %s; tags are the soundsep tags."
            % series_name)
    if n_dup:
        desc += (" %d segments in a file's repeated pre-roll that were also segmented in the previous file "
                 "were dropped (their tags kept)." % n_dup)
    if not refs:
        desc += " No timeseries column (see %s)." % files_table
    st = TimeIntervals(name=segments_table, description=desc)
    st.add_column(name="segment_id", description="soundsep SegmentID")
    st.add_column(name="file", description="WAV file the segment is in")
    for a, b, s, tags, _ in kept:
        st.add_row(start_time=float(a / rate), stop_time=float(b / rate), tags=sorted(tags),
                   **(dict(timeseries=[TimeSeriesReference(a, b - a, ts)]) if refs else {}),
                   segment_id=int(s.segment_id), file=s.file)
    return st


def add_soundsep_segments(nwb_path, soundsep_dir, series_name="audio_hq", files_table="audio_hq_files",
                          segments_table="audio_hq_segments", soundsep_channel=0):
    """Add a soundsep segmentation of the WAVs to an NWB that already has the high-rate audio
    (write_hq_audio_nwb / make_audio_only_nwb), without rewriting the audio. Each file is placed
    where intervals/<files_table> puts it. Also writes intervals/soundsep_segments on channel
    soundsep_channel (None: don't) for soundsep's 'Open NWB file...' -- of acquisition/audio, or of
    audio_hq when there is no acquisition/audio, so 0 for an audio-only NWB.
    Returns (segments written, pre-roll duplicates dropped, segments in the project, soundsep view written)."""
    from pynwb import NWBHDF5IO
    segments = read_soundsep_segments(soundsep_dir)
    with NWBHDF5IO(nwb_path, "r+") as io:
        nwb = io.read()
        if segments_table in nwb.intervals:
            raise ValueError("intervals/%s already exists in %s" % (segments_table, nwb_path))
        ts = nwb.acquisition[series_name]
        rate, n_grid = float(ts.rate), int(ts.data.shape[0])
        ft = nwb.intervals[files_table].to_dataframe(index=True).sort_values("start_time")
        grid0 = np.round(ft.start_time.to_numpy() * rate).astype(np.int64)
        frames = np.round(ft.stop_time.to_numpy() * rate).astype(np.int64) - grid0
        kept, n_dup = _place_segments(segments, ft.file.tolist(), grid0, frames, n_grid, rate)
        refs = n_grid <= np.iinfo(np.int32).max
        nwb.add_time_intervals(_segments_table(kept, n_dup, rate, ts, refs, series_name, files_table, segments_table))
        io.write(nwb)
    viewed = False
    if soundsep_channel is not None:
        viewed = write_soundsep_view(nwb_path, ((a / rate, b / rate, int(s.segment_id), tags) for a, b, s, tags, _ in kept),
                                     source_channel=int(soundsep_channel))
    return len(kept), n_dup, len(segments), viewed


def write_hq_audio_nwb(nwb_path, files, rate, n_grid, segments=None, series_name="audio_hq",
                       files_table="audio_hq_files", segments_table="audio_hq_segments", fits=None,
                       mic_shift_ms=None, chunk_s=1.0, read_wav=None, progress=True, soundsep_channel=None,
                       description=None, files_description=None):
    """Add the high-rate audio, its files table and (optionally) segments to an existing NWB

    files : from align_sessions (only rows with in_recording and a path are written)
    rate : the grid rate (the FeedbackPlease rate); n_grid : grid length (samples)
    segments : from read_soundsep_segments, or None
    soundsep_channel : if given, also write the segments as intervals/soundsep_segments on that
        channel of acquisition/audio (see write_soundsep_view), unless the NWB already has one.
    description, files_description : replace the default (Intan-aligned) descriptions of the series
        and the files table.
    Safe to rerun after an interruption: the audio is (re)written in place, the tables last.
    Returns (files written, segments written, soundsep view written).
    """
    import h5py
    from hdmf.backends.hdf5 import H5DataIO
    from pynwb import NWBHDF5IO, TimeSeries
    from pynwb.base import TimeSeriesReference
    from pynwb.epoch import TimeIntervals
    import soundfile as sf

    read_wav = read_wav or (lambda p: sf.read(p, dtype="float32", always_2d=True)[0][:, 0])
    files = files[files.in_recording & files.path.notna()].sort_values("start_time").reset_index(drop=True)
    grid0 = np.round(files.start_time.to_numpy() * rate).astype(np.int64)
    chunk = int(round(chunk_s * rate))

    # 1) the (empty) series
    with NWBHDF5IO(nwb_path, "r+") as io:
        nwb = io.read()
        if series_name not in nwb.acquisition:
            desc = ("Microphone recorded by FeedbackPlease at %g Hz on its own clock, one WAV per song; each "
                    "WAV is placed in Intan time from a fit of FeedbackPlease 'song on' events to the Intan "
                    "Song line (see intervals/%s). Zeros between files: nothing was recorded there."
                    % (rate, files_table))
            if fits:
                desc += " Clock fits: " + "; ".join(
                    "%s: drift %+.2f ppm, %d/%d song-on matched, residual 5-95%% %.2f..%.2f ms" % (
                        f["session"], f["drift_ppm"], f["n_matched"], f["n_song_on"], f["resid_ms_p5"],
                        f["resid_ms_p95"]) for f in fits)
            if description:
                desc = description
            elif mic_shift_ms:
                desc += (". Then shifted by %+.3f ms, the median lag against the Intan microphone (the Song TTL "
                         "is raised a little after the sound; see mic_lag_ms in intervals/%s)" % (mic_shift_ms, files_table))
            ts = TimeSeries(name=series_name, data=H5DataIO(shape=(int(n_grid),), dtype=np.float32, chunks=(chunk,),
                                                          compression="gzip", compression_opts=4, fillvalue=0.0),
                            rate=float(rate), starting_time=0.0, unit="V", description=desc,
                            comments="Written by songephys.pipeline.hq_audio")
            nwb.add_acquisition(ts)
            io.write(nwb)

    # 2) the audio, straight into the dataset (only chunks that hold audio get stored)
    with h5py.File(nwb_path, "r+") as h:
        d = h["acquisition"][series_name]["data"]
        if d.shape[0] != n_grid:
            raise ValueError("%s already exists with %d samples, expected %d" % (series_name, d.shape[0], n_grid))
        it = range(len(files))
        if progress:
            import tqdm
            it = tqdm.tqdm(it, desc="writing %s" % series_name)
        written_end = 0
        for i in it:
            x = read_wav(files.path[i])
            a = int(grid0[i])
            n = min(len(x), int(n_grid) - a)
            if a < 0 or n <= 0:
                continue
            # When song restarts soon after a file ends, the next file's pre-roll repeats the end of the
            # previous one: keep the earlier file there and write only the new part of this one.
            skip = max(0, min(n, written_end - a))
            if skip < n:
                d[a + skip:a + n] = x[skip:n]
            written_end = max(written_end, a + n)

    # 3) the tables
    with NWBHDF5IO(nwb_path, "r+") as io:
        nwb = io.read()
        ts = nwb.acquisition[series_name]
        for name in (files_table, segments_table):
            if name in nwb.intervals:
                raise ValueError("intervals/%s already exists in %s" % (name, nwb_path))
        # The spec stores a reference's idx_start as int32: past 2**31 samples (5.96 h at 100 kHz) the tables
        # can't reference the series, and start/stop_time are what locates a row in it.
        refs = int(n_grid) <= np.iinfo(np.int32).max
        fdesc = files_description or (
            "FeedbackPlease song WAVs placed in %s. song_ttl_time: the Intan Song edge of the file's first "
            "'song on' (pre-roll after the file start); residual_ms: that edge minus the clock fit." % series_name)
        if not refs:
            fdesc += (" No timeseries column: %s is longer than an NWB time series reference can index "
                      "(2**31 samples); use start_time * rate." % series_name)
        ft = TimeIntervals(name=files_table, description=fdesc)
        for col, desc in [("file", "WAV file name"), ("session", "FeedbackPlease session"),
                          ("fp_start_sample", "first sample on the FeedbackPlease clock"),
                          ("song_ttl_time", "Intan Song rising edge matched to the file (s)"),
                          ("residual_ms", "Song edge minus the clock fit (ms)")]:
            ft.add_column(name=col, description=desc)
        has_mic = "mic_lag_ms" in files
        if has_mic:
            ft.add_column(name="mic_lag_ms", description=(
                "remaining lag of the Intan microphone vs this file after placement (ms; negative = the sound "
                "is earlier in the Intan mic)"))
            ft.add_column(name="mic_r", description="normalized cross-correlation of that peak")
        for i, f in files.iterrows():
            n = min(int(f.frames), int(n_grid) - int(grid0[i]))
            # add_row (not add_interval): the sample range is given exactly, not recomputed from times
            ft.add_row(start_time=float(grid0[i] / rate), stop_time=float((grid0[i] + n) / rate), tags=[],
                            **(dict(timeseries=[TimeSeriesReference(int(grid0[i]), int(n), ts)]) if refs else {}),
                            file=f.file, session=f.session, fp_start_sample=np.int64(f.fp_start_sample),
                            song_ttl_time=float(f.song_ttl_time), residual_ms=float(f.residual_ms),
                            **(dict(mic_lag_ms=float(f.mic_lag_ms), mic_r=float(f.mic_r)) if has_mic else {}))
        nwb.add_time_intervals(ft)
        n_seg = 0
        kept = []
        if segments is not None and len(segments):
            kept, n_dup = _place_segments(segments, files.file, grid0, files.frames, n_grid, rate)
            nwb.add_time_intervals(_segments_table(kept, n_dup, rate, ts, refs, series_name, files_table,
                                                   segments_table))
            n_seg = len(kept)
        io.write(nwb)
    viewed = False
    if soundsep_channel is not None and kept:
        viewed = write_soundsep_view(nwb_path, ((a / rate, b / rate, int(s.segment_id), tags) for a, b, s, tags, _ in kept),
                                     source_channel=int(soundsep_channel))
    return len(files), n_seg, viewed


# ---------------------------------------------------------------------------
# Audio-only NWB (no Intan recording): FeedbackPlease's own clock is the timeline
# ---------------------------------------------------------------------------

# FeedbackPlease events -> ttl_events names used by the Intan pipeline (and songephys.analysis.motifs)
FP_TTL_NAMES = {"song on": "Song", "match": "Match", "feedback1": "Feedback", "feedback2": "Feedback",
                "pulse feedback": "Pulse feedback"}


def place_on_own_clock(sessions):
    """Place every WAV on the FeedbackPlease clock: time 0 = sample 0 of the first session.

    Later sessions are placed by their wall-clock start. Same columns as align_sessions (song_ttl_time
    and residual_ms are NaN: there is no Intan Song line). in_recording = the WAV is on disk.
    Returns (files, t_ref = wall clock of time 0).
    """
    t_ref = min(s["wall0"] for s in sessions)
    rows = []
    for s in sessions:
        off = (s["wall0"] - t_ref).total_seconds()
        for _, f in s["songs"].iterrows():
            start, frames = int(f.start_sample), int(f.end_sample) - int(f.start_sample)
            rows.append(dict(session=s["name"], file=os.path.basename(f.file), path=f.path, frames=frames,
                             fp_start_sample=start, start_time=off + start / s["rate"],
                             stop_time=off + (start + frames) / s["rate"], song_ttl_time=np.nan,
                             residual_ms=np.nan, in_recording=f.path is not None))
    return pd.DataFrame(rows), t_ref


def _fp_ttl_pulse_s(audio_dir, session_name):
    ini = os.path.join(audio_dir, session_name + "_settings.ini")
    if os.path.exists(ini):
        m = re.search(r"^\s*fb\.ttl_pulse_ms\s*=\s*([0-9.]+)", open(ini).read(), re.M)
        if m:
            return float(m.group(1)) / 1000.0
    return np.nan


def write_feedbackplease_events(nwb_path, sessions, t_ref, t_max, audio_dir=None):
    """acquisition/ttl_events (Song, Match, Feedback from FeedbackPlease's log, in the format the Intan
    pipeline writes) and acquisition/feedbackplease_events (the whole log). Only events up to t_max (s)."""
    from hdmf.common import DynamicTable, VectorData
    from pynwb import NWBHDF5IO

    ttl_rows, log = [], []
    for s in sessions:
        off = (s["wall0"] - t_ref).total_seconds()
        ev = s["events"].copy()
        ev["t"] = off + ev["sample"].to_numpy(np.float64) / s["rate"]
        ev = ev[ev.t <= t_max].copy()
        ev["session"] = s["name"]
        log.append(ev)
        pulse = _fp_ttl_pulse_s(audio_dir, s["name"]) if audio_dir else np.nan
        offs = np.sort(ev[ev.event == "song off"].t.to_numpy())
        for t in ev[ev.event == "song on"].t:
            j = np.searchsorted(offs, t)
            ttl_rows.append((float(t), "Song", float(offs[j] - t) if j < len(offs) else np.nan))
        for e, name in FP_TTL_NAMES.items():
            if e == "song on":
                continue
            sel = ev[ev.event == e]
            detail = sel.detail.fillna("").astype(str)
            if e == "match":  # a match with no song detected is blocked: no Match TTL
                sel, detail = sel[~detail.str.contains("blocked")], detail[~detail.str.contains("blocked")]
            # random feedback (played while not singing) raises the same TTL, but the log says which it was
            ttl_rows += [(float(t), "Random feedback" if name == "Feedback" and d == "random" else name, pulse)
                         for t, d in zip(sel.t, detail)]
    ttl_rows.sort()
    log = pd.concat(log, ignore_index=True)
    types = {n: i for i, n in enumerate(dict.fromkeys(list(FP_TTL_NAMES.values()) + ["Random feedback"]))}

    def table(name, description, cols):
        # whole columns at once (FeedbackPlease samples exceed 32 bits, and add_row is slow for 100k rows)
        return DynamicTable(name=name, description=description,
                            columns=[VectorData(name=c, description=d, data=v) for c, d, v in cols])

    tt = pd.DataFrame(ttl_rows, columns=["time", "name", "duration"])
    ttl = table("ttl_events", (
        "Not recorded TTLs: the events FeedbackPlease logged (and output as TTLs), on its own clock. "
        "Song: 'song on' (duration to 'song off'); Match: target detected with song on; Feedback: feedback 1 or "
        "2 fired after a detection; Random feedback: feedback fired at random while not singing (same TTL line); "
        "duration of Match/Feedback = fb.ttl_pulse_ms. ttl_type: %s" % types), [
        ("timestamp", "time of the event (s)", tt.time.to_numpy(np.float64)),
        ("ttl_type", "type of the event", tt.name.map(types).to_numpy(np.int64)),
        ("ttl_name", "name of the event", tt.name.astype(str).tolist()),
        ("duration", "duration (s)", tt.duration.to_numpy(np.float64))])
    fpe = table("feedbackplease_events", (
        "FeedbackPlease's event log (*_session_events.csv): onsets, offsets, syllable codes, song on/off, "
        "matches, feedback. timestamp = s on the NWB timeline; sample = FeedbackPlease sample in its session."), [
        ("timestamp", "time (s)", log.t.to_numpy(np.float64)),
        ("session", "FeedbackPlease session", log.session.astype(str).tolist()),
        ("sample", "FeedbackPlease sample", log["sample"].to_numpy(np.int64)),
        ("event", "event", log.event.astype(str).tolist()),
        ("value", "detection value at the event", log.value.to_numpy(np.float64)),
        ("detail", "detail", log.detail.fillna("").astype(str).tolist())])

    with NWBHDF5IO(nwb_path, "r+") as io:
        nwb = io.read()
        nwb.add_acquisition(ttl)
        nwb.add_acquisition(fpe)
        io.write(nwb)
    return tt, log


def make_audio_only_nwb(audio_dir, nwb_path, session_description, subject_id=None, notes=None,
                        progress=True, soundsep_dir="auto"):
    """An NWB from FeedbackPlease recordings alone (no Intan): acquisition/audio_hq,
    intervals/audio_hq_files, acquisition/ttl_events and acquisition/feedbackplease_events.

    Time 0 = FeedbackPlease sample 0 (session_start_time). The series ends with the last WAV on
    disk. soundsep_dir: a soundsep project of the WAVs (FeedbackPlease's 'Make soundsep project', or
    one made in soundsep on the WAV folder; see read_soundsep_segments); its segments become
    intervals/audio_hq_segments and intervals/soundsep_segments (on audio_hq, so soundsep's Open NWB
    file... shows them). "auto" = <audio_dir>/../soundsep if it is a soundsep project, None = no
    segments. Segments can also be added later with add_soundsep_segments.
    Returns (files, ttl, sessions, t_ref, n_segments).
    """
    is_project = lambda d: any(os.path.exists(os.path.join(d, n)) for n in ("feedbackplease_files.csv", "soundsep.yaml"))
    if soundsep_dir == "auto":
        cand = os.path.join(os.path.dirname(os.path.abspath(audio_dir)), "soundsep")
        soundsep_dir = cand if is_project(cand) else None
    elif soundsep_dir and not is_project(soundsep_dir):
        raise ValueError("%s is not a soundsep project (no soundsep.yaml or feedbackplease_files.csv)" % soundsep_dir)
    segments = read_soundsep_segments(soundsep_dir) if soundsep_dir else None
    from uuid import uuid4
    from dateutil.tz import tzlocal
    from pynwb import NWBFile, NWBHDF5IO
    from pynwb.file import Subject

    if os.path.exists(nwb_path):
        raise FileExistsError(nwb_path)
    sessions = read_feedbackplease_sessions(audio_dir)
    if not sessions:
        raise ValueError("No FeedbackPlease *_session_songs.csv with songs in %s" % audio_dir)
    rates = sorted({s["rate"] for s in sessions})
    if len(rates) != 1:
        raise ValueError("FeedbackPlease sessions at different rates: %s" % rates)
    rate = rates[0]
    files, t_ref = place_on_own_clock(sessions)
    on_disk = files[files.in_recording]
    if not len(on_disk):
        raise ValueError("None of the listed WAVs are on disk under %s" % audio_dir)
    t_max = float(on_disk.stop_time.max())
    n_grid = int(np.ceil(t_max * rate))

    nwb = NWBFile(session_description=session_description, identifier=str(uuid4()),
                  session_start_time=t_ref.replace(tzinfo=tzlocal()), notes=notes,
                  experimenter=["Thomas, Logan"], lab="Theunissen Lab",
                  institution="University of California, Berkeley",
                  subject=Subject(subject_id=subject_id) if subject_id else None)
    os.makedirs(os.path.dirname(os.path.abspath(nwb_path)), exist_ok=True)
    with NWBHDF5IO(nwb_path, "w") as io:
        io.write(nwb)

    desc = ("Microphone recorded by FeedbackPlease at %g Hz, one WAV per song (song-triggered, with a pre-roll). "
            "No Intan recording: time 0 = FeedbackPlease sample 0 of session %s; each WAV is placed at its "
            "logged first sample (see intervals/audio_hq_files). Zeros between files: nothing was recorded there."
            % (rate, sessions[0]["name"]))
    _, n_seg, _ = write_hq_audio_nwb(
        nwb_path, files, rate, n_grid, segments=segments, fits=None, progress=progress, description=desc,
        files_description="FeedbackPlease song WAVs placed in audio_hq on FeedbackPlease's clock "
                          "(song_ttl_time / residual_ms: NaN, no Intan recording).",
        soundsep_channel=0 if segments is not None else None)  # audio_hq is the only (1-channel) audio
    ttl, _ = write_feedbackplease_events(nwb_path, sessions, t_ref, t_max, audio_dir)
    return files, ttl, sessions, t_ref, n_seg
