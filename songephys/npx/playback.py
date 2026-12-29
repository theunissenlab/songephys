"""Stimulus playback trials from an ephys_playback run, for intervals/playback_trials.

ephys_playback plays each sound with a pulse code (stimulus ID + trial number) followed by one
pulse as long as the sound, all on one digital line, and writes a ``*_trials.csv`` log. Times
come from the recorded line, names and blocks from the log. Off unless the bird config has:

    playback:
      line: 5                                 # NI digital line with the code
      code_dir: G:\\Code\\ephys_playback        # only needed if the package is not installed
      max_duration_error_ms: 2.0              # decoded vs logged sound length
    sessions:
      <run>:
        playback_logs: [<name>_trials.csv]    # in the order played; relative to the raw run folder

Optional, off by default: ``save_waveforms: true`` in the playback block stores every sound file that
was played in stimulus/presentation/playback_stimuli. Files are found through the run's
``*_stimuli.csv`` (written by ephys_playback, next to the trial log) or as ``stimulus_dir`` + stimuli_path.
``stimulus_info: [a.csv, ...]`` adds columns about the sounds, joined on the CSVs' ``file`` column.

Leave the line out of ni.digital_lines (and ni.syllable_code_lines): every trial has 34 pulses on it.
"""
import os
import sys

import numpy as np
import pandas as pd


def import_decoder(code_dir=None):
    """ephys_playback.code, from the environment or else from a checkout in code_dir."""
    try:
        from ephys_playback import code
    except ImportError:
        if not code_dir:
            raise ImportError("ephys_playback is not installed: set playback.code_dir in the config")
        sys.path.insert(0, str(code_dir))
        try:
            from ephys_playback import code
        finally:
            sys.path.remove(str(code_dir))
    return code


def split_runs(decoded):
    """Run number (0, 1, ...) of each decoded row: trial numbers restart at 1 in every run."""
    good = decoded.trial[decoded.code_ok].astype(int)
    run = (good.diff() <= 0).cumsum()
    return run.reindex(decoded.index).ffill().bfill().fillna(0).astype(int)


def playback_trials(bits, fs, logs, decoder, max_duration_error_s=0.002):
    """One row per sound that was played and matches its log, in time order.

    bits: 0/1 trace of the playback line; logs: the runs' ``*_trials.csv``, in the order played.
    Also returns a summary with one row per run (decoded, matched, played but not matched)."""
    decoded = decoder.decode_edges(*decoder.line_edges(bits), fs)
    is_test = (decoded.stim_id == decoder.MAX_STIM_ID) & (decoded.trial == decoder.MAX_TRIAL)
    decoded = decoded[~is_test.fillna(False).astype(bool)].reset_index(drop=True)
    if len(decoded) == 0:
        raise ValueError("No playback codes found: check playback.line")
    run = split_runs(decoded)
    if run.nunique() != len(logs):
        raise ValueError("Found %d playback run(s) in the recording but %d log(s) are listed"
                         % (run.nunique(), len(logs)))
    parts, summary = [], []
    for (_, rows), path in zip(decoded.groupby(run), logs):
        log = pd.read_csv(path)
        m = decoder.match_trials(rows, log, max_duration_error_s)
        keep = m[m.matched & (m.status == 'played')]
        played = log[log.status == 'played']
        missing = played.trial[~played.trial.isin(keep.trial)].tolist()
        name = os.path.basename(str(path))
        uid = name[:-len('_trials.csv')] if name.endswith('_trials.csv') else os.path.splitext(name)[0]
        summary.append(dict(experiment_uid=uid, n_decoded=len(rows), n_played=len(played),
                            n_matched=len(keep), missing=missing))
        base = keep.stim_name.str.split('/').str[-1]
        parts.append(pd.DataFrame(dict(
            start_time=keep.onset_s.astype(float), stop_time=keep.offset_s.astype(float),
            label=base.str.replace(r'\.wav$', '', case=False, regex=True),
            trial_num=keep.trial.astype(int), experiment_uid=uid, stimuli_name=base,
            stimuli_path=keep.stim_name, stim_id=keep.stim_id.astype(int), block=keep.block.astype(int),
            block_name=keep.block_name.astype(str), block_repeat=keep.block_repeat.astype(int))))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(summary)


COLUMNS = {
    'start_time': 'sound onset (s), from the playback line',
    'stop_time': 'sound offset (s), from the playback line',
    'label': 'stimulus file name without extension',
    'trial_num': 'trial number within the playback run',
    'experiment_uid': 'playback run (base name of its trial log)',
    'stimuli_name': 'stimulus file name',
    'stimuli_path': 'stimulus path as logged, below the folder shared by all stimuli of the run',
    'stim_id': 'stimulus ID sent on the line; only valid within its run',
    'block': 'position of the block in the run, from 1',
    'block_name': 'block name',
    'block_repeat': 'which repeat of that block, from 1',
}


STIMULUS_COLUMNS = {
    'stimuli_name': 'stimulus file name, as in intervals/playback_trials',
    'waveform': 'samples of the sound file, unscaled, in the file\'s own sample type and rate',
    'sample_rate': 'samples per second of the waveform',
    'sample_format': 'sample type in the file. PCM_24 is held in the top 24 bits of int32, so full scale is 2**31 '
                     '(2**15 for PCM_16, 1 for FLOAT)',
    'channels': 'number of sound channels',
    'duration_s': 'length of the waveform (s)',
    'n_trials': 'rows of intervals/playback_trials that played this sound',
    'stimuli_path': 'stimulus path, as in intervals/playback_trials',
    'source_file': 'file the waveform was read from',
    'file_modified': 'when that file was last changed (UTC)',
    'sha256': 'SHA-256 of that file',
}
_DTYPES = {'PCM_16': 'int16', 'PCM_24': 'int32', 'PCM_32': 'int32', 'FLOAT': 'float32', 'DOUBLE': 'float64'}


def stimulus_files(logs, stimulus_dir=None):
    """{stimuli_path: sound file}, from the ``*_stimuli.csv`` next to each trial log, or else below stimulus_dir."""
    out = {}
    for log in logs:
        p = str(log)
        listed = p[:-len('_trials.csv')] + '_stimuli.csv' if p.endswith('_trials.csv') else ''
        known = {}
        if stimulus_dir is None and os.path.exists(listed):
            t = pd.read_csv(listed)
            known = dict(zip(t.stim_name, t.path))
        for name in pd.read_csv(p).stim_name.unique():
            if name not in known and stimulus_dir is None:
                raise ValueError("No file known for %s: set playback.stimulus_dir" % name)
            f = str(known[name] if name in known else os.path.join(str(stimulus_dir), name))
            if out.setdefault(name, f) != f:
                raise ValueError("%s is two different files in two runs: %s and %s" % (name, out[name], f))
    return out


def playback_stimuli(trials, files, info=None, max_duration_error_s=0.002):
    """{column: (data, description)}, one row per sound in ``trials``, sorted by path.

    Stops if a file is missing, or if its length differs from any trial that played it. info: optional table
    joined on its ``file`` column (all sounds must be listed)."""
    import hashlib
    import io
    import soundfile as sf
    rows, length = [], (trials.stop_time - trials.start_time)
    for path, t in trials.groupby('stimuli_path'):
        with open(files[path], 'rb') as f:
            raw = f.read()
        with sf.SoundFile(io.BytesIO(raw)) as f:
            if f.subtype not in _DTYPES:
                raise ValueError("%s: sample type %s is not supported" % (files[path], f.subtype))
            fs, fmt, nch, x = f.samplerate, f.subtype, f.channels, f.read(dtype=_DTYPES[f.subtype])
        err = (length[t.index] - len(x) / fs).abs().max()
        if err > max_duration_error_s:
            raise ValueError("%s is not the sound that was played: its length differs by %.1f ms"
                             % (files[path], err * 1000))
        rows.append(dict(stimuli_name=t.stimuli_name.iloc[0], waveform=x, sample_rate=float(fs),
                         sample_format=fmt, channels=nch, duration_s=len(x) / fs,
                         n_trials=len(t), stimuli_path=path, source_file=str(files[path]),
                         file_modified=pd.Timestamp(os.path.getmtime(files[path]), unit='s').isoformat(timespec='seconds'),
                         sha256=hashlib.sha256(raw).hexdigest()))
    if len({(r['sample_format'], r['channels']) for r in rows}) != 1:
        raise ValueError("The sounds differ in sample type or number of channels, so they cannot share a column")
    cols = {c: ([r[c] for r in rows], d) for c, d in STIMULUS_COLUMNS.items()}
    if info is not None:
        if info.file.duplicated().any():
            raise ValueError("stimulus_info lists a file twice")
        t = info.set_index('file').reindex([r['stimuli_name'] for r in rows])
        missing = [r['stimuli_name'] for r in rows if r['stimuli_name'] not in set(info.file)]
        if missing:
            raise ValueError("Not in stimulus_info: %s" % missing)
        for c in t.columns:
            if c not in cols:
                v = t[c]
                cols[c] = (v.to_numpy() if v.dtype.kind in 'ifb' else v.fillna('').astype(str).tolist(), 'from stimulus_info')
    return cols


def session_playback_stimuli(cfg, session, trials):
    """playback_stimuli for one session of a BirdConfig; trials = its intervals/playback_trials."""
    pb = cfg['playback']
    logs = [cfg.raw_run_dir(session) / p for p in cfg.session(session)['playback_logs']]
    info = [pd.read_csv(p) for p in pb.get('stimulus_info') or []]
    return playback_stimuli(trials, stimulus_files(logs, pb.get('stimulus_dir')), pd.concat(info, ignore_index=True) if info else None,
                            float(pb.get('max_duration_error_ms', 2.0)) / 1000)


def session_playback_trials(cfg, session):
    """playback_trials for one session of a BirdConfig, from the CatGT NI file."""
    from .spikeglx import decode_bits, memmap_bin, ni_digital_word_index, sample_rate
    pb = cfg['playback']
    run = cfg.catgt_run(session)
    meta = run.ni_meta
    bits = decode_bits(memmap_bin(run.ni_bin, meta)[:, ni_digital_word_index(meta)], int(pb['line']))
    logs = [cfg.raw_run_dir(session) / p for p in cfg.session(session)['playback_logs']]
    trials, summary = playback_trials(np.asarray(bits), sample_rate(meta), logs, import_decoder(pb.get('code_dir')),
                                      float(pb.get('max_duration_error_ms', 2.0)) / 1000)
    for s in summary.itertuples():
        print("Playback %s: %d codes decoded, %d of %d played trials matched"
              % (s.experiment_uid, s.n_decoded, s.n_matched, s.n_played))
        if s.missing:
            print("WARNING: played but not matched, left out of the NWB: trials %s" % s.missing)
    if len(trials) == 0:
        raise ValueError("No playback trials match the logs: check playback_logs")
    return trials, summary
