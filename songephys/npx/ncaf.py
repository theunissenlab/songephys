"""Readers for the NCAF closed-loop outputs (NCAF_outs/{session}/)."""
import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

_KV = re.compile(r'(\w+)=(\S*)')


def parse_decisions_log(path):
    """decisions.log -> one row per decision, with the matching TRIGGER line joined on.

    SYLLABLE lines are detections of the targeted syllable with the online
    spike-count decision; a TRIGGER line (same imec_onset_sample) is written
    when feedback was delivered. BLANKED lines (detections thrown out because
    they came right after a feedback pulse) become rows with closed='blanked'.
    Other line kinds (e.g. THRESHOLD) are ignored: each decision already logs
    its threshold. Unknown keys are tolerated; `total_count` is kept when the
    SYLLABLE lines log it (newer count rule) and is NaN otherwise.
    """
    sylls, trigs, blanked = [], [], []
    with open(path) as f:
        for line in f:
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            kv = dict(_KV.findall(parts[1]))
            if parts[0] == 'SYLLABLE':
                sylls.append(kv)
            elif parts[0] == 'TRIGGER':
                trigs.append(kv)
            elif parts[0] == 'BLANKED':
                blanked.append(kv)
    syl = pd.DataFrame(sylls)
    if 'total_count' not in syl:
        syl['total_count'] = np.nan
    for c in ('code', 'ni_onset_sample', 'imec_onset_sample', 'count', 'total_count', 'threshold', 'triggered'):
        syl[c] = pd.to_numeric(syl[c])
    syl['triggered'] = syl['triggered'].astype(bool)
    for c in ('sub_counts', 'pair_counts', 'spikes_ms'):
        syl[c] = [np.array([float(x) for x in v.split(',') if x != ''], dtype=float) for v in syl[c].fillna('')]
    syl['ms_after_pulse'] = np.nan
    trg_cols = ['decision_imec_sample', 'pulse_imec_sample', 'pulse_ms', 'window_start_ms', 'window_end_ms']
    if len(trigs):
        trg = pd.DataFrame(trigs)
        for c in ('imec_onset_sample', 'decision_imec_sample', 'pulse_imec_sample', 'pulse_ms'):
            trg[c] = pd.to_numeric(trg[c])
        w = trg['window_ms'].str.split('-', expand=True).astype(float)
        trg['window_start_ms'], trg['window_end_ms'] = w[0], w[1]
        # only TRIGGER-specific fields are joined, so keys both line kinds log (count, total_count) don't collide
        trg = trg[['imec_onset_sample'] + trg_cols].drop_duplicates('imec_onset_sample')
        syl = syl.merge(trg, on='imec_onset_sample', how='left')
    else:
        for c in trg_cols:
            syl[c] = np.nan
    if blanked:
        b = pd.DataFrame(blanked)
        for c in ('code', 'ni_onset_sample', 'imec_onset_sample', 'ms_after_do_pulse'):
            b[c] = pd.to_numeric(b[c])
        rows = pd.DataFrame({
            'mode': syl['mode'].iloc[0] if len(syl) else '', 'code': b.code, 'ni_onset_sample': b.ni_onset_sample,
            'imec_onset_sample': b.imec_onset_sample, 'count': np.nan, 'total_count': np.nan, 'threshold': np.nan,
            'triggered': False, 'closed': 'blanked', 'ms_after_pulse': b.ms_after_do_pulse})
        for c in ('sub_counts', 'pair_counts', 'spikes_ms'):
            rows[c] = [np.array([], dtype=float) for _ in range(len(rows))]
        for c in trg_cols:
            rows[c] = np.nan
        syl = pd.concat([syl, rows], ignore_index=True)
    return syl.sort_values('imec_onset_sample', kind='stable').reset_index(drop=True)


def find_sessions(ncaf_root):
    """NCAF sessions under an ncaf_outs folder, oldest first.

    Either ncaf_outs/ holds one session's files directly (older layout), or each
    subfolder holding a decisions.log is a session. Sessions are ordered by
    their first logged sample, not by folder name. Returns [(label, path)]."""
    root = Path(ncaf_root)
    if (root / 'decisions.log').exists():
        return [(root.name, root)]
    found = []
    for d in sorted(p for p in root.iterdir() if (p / 'decisions.log').exists()):
        dec = parse_decisions_log(d / 'decisions.log')
        found.append((int(dec.imec_onset_sample.min()) if len(dec) else np.iinfo(np.int64).max, d.name, d))
    return [(name, path) for _, name, path in sorted(found)]


def read_session_settings(session_dir):
    """Optional session.yaml written by NCAF (settings, start/stop samples); {} if absent."""
    p = Path(session_dir) / 'session.yaml'
    if not p.exists():
        return {}
    import yaml
    with open(p) as f:
        return yaml.safe_load(f) or {}


def read_syllable_times(path):
    """syllableTimes.txt -> DataFrame(code, ni_sample, imec_sample) (absolute samples)."""
    return pd.read_csv(path, header=None, names=['code', 'ni_sample', 'imec_sample'])


def read_spike_times(path):
    """spikeTimes.txt -> absolute imec samples of online-detected target spikes."""
    if os.path.getsize(path) == 0:
        return np.array([], dtype=np.int64)
    return np.atleast_1d(np.loadtxt(path, dtype=np.int64))


def read_filters(filter_dir):
    """filters/{kind}_{template}.bin -> one dict per target template."""
    out = []
    templates = sorted({int(re.search(r'_(\d+)\.bin$', f).group(1))
                        for f in glob.glob(os.path.join(filter_dir, '*_*.bin'))})
    for t in templates:
        def _read(kind, dtype):
            p = os.path.join(filter_dir, f'{kind}_{t}.bin')
            return np.fromfile(p, dtype=dtype) if os.path.exists(p) else None
        channels = _read('channels', '<i4')
        filt = _read('filter', '<f8')
        if filt is not None and channels is not None and len(channels) and filt.size % len(channels) == 0:
            filt = filt.reshape(len(channels), -1)
        thr = _read('threshold', '<f8')
        car = _read('car_shank', '<i4')
        out.append(dict(template=t, channels=channels, filter=filt,
                        threshold=float(thr[0]) if thr is not None else np.nan,
                        car_shank=int(car[0]) if car is not None else -1))
    return out
