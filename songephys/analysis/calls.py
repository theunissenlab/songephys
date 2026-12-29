"""Call detection, call-type clustering and call-locked unit responses for Neuropixels (npx) sessions.

Shared code for the notebooks in ``notebooks/ra_calls/`` (modelled on ``notebooks/motifs``):

1. ``01_call_detection``   threshold the microphone envelope -> one row per call (no hand segments).
2. ``02_call_clustering``  spectrogram per call -> UMAP -> HDBSCAN -> manual merge / name / caller.
3. ``03_call_responses``   per good unit: raster + PSTH for each call type, response vs silent baseline.

Data conventions (npx NWB written by ``song npx-gen-nwb``):

- microphones are ``acquisition/<mic>`` TimeSeries (int16 counts x ``conversion`` = volts) at the NI rate,
  starting at t = 0 on the NI clock (seconds along the CatGT-concatenated NI file);
- spikes come from the Kilosort dir: ``spike_times_ni_sec.npy`` (NI clock, one entry per spike in the same
  order as ``spike_clusters.npy``, so phy merges/splits stay valid) and phy's labels in
  ``cluster_group.tsv``. The NWB ``units`` table is a snapshot taken when the NWB was built; reading the
  Kilosort dir picks up phy curation saved since.

The clustering / PSTH machinery is reused from :mod:`songephys.analysis.motifs`; a session plays the
role of a "site" there (``calls.site`` = session name).
"""
import os

import h5py
import numpy as np
import pandas as pd

from . import motifs as M


# ---------------------------------------------------------------------------
# Session / audio
# ---------------------------------------------------------------------------

class NWBAudio:
    """Microphone reader with the interface ``motifs`` expects (read / fs / uses_hq / source).

    ``mic`` is the acquisition name used for spectrograms (e.g. 'mic1'); ``read(..., channel=name)``
    reads any other acquisition TimeSeries (e.g. 'mic2'). Audio is returned in volts.
    """

    def __init__(self, nwb, mic='mic1', name=None):
        self.nwb = nwb
        self.mic = mic
        self.name = name or os.path.splitext(os.path.basename(nwb))[0]
        self._f = h5py.File(nwb, 'r', rdcc_nbytes=64 * 1024 ** 2)

    def _ts(self, channel=None):
        return self._f['acquisition/' + (channel if isinstance(channel, str) else self.mic)]

    def mics(self):
        """Acquisition TimeSeries that look like audio (1-D, rate attr, volts)."""
        out = []
        for k, g in self._f['acquisition'].items():
            if isinstance(g, h5py.Group) and 'data' in g and 'starting_time' in g and g['data'].ndim == 1 \
                    and g['data'].attrs.get('unit', b'') in (b'volts', 'volts') and k != 'ni_digital':
                out.append(k)
        return out

    def fs(self, name=None, channel=None):
        return float(self._ts(channel)['starting_time'].attrs['rate'])

    def uses_hq(self, name=None, channel=None):
        return True  # use SpecParams 'linear' scale under freq_scale='auto'

    def source(self, name=None, channel=None):
        return 'acquisition/%s' % (channel if isinstance(channel, str) else self.mic)

    def duration(self, name=None, channel=None):
        g = self._ts(channel)
        return g['data'].shape[0] / self.fs(channel=channel)

    def read(self, name=None, t0=0.0, t1=None, channel=None):
        g = self._ts(channel)
        d, fs = g['data'], self.fs(channel=channel)
        ts = float(g['starting_time'][()])
        conv = float(d.attrs.get('conversion', 1.0))
        i0 = max(int(round((t0 - ts) * fs)), 0)
        i1 = d.shape[0] if t1 is None else min(int(round((t1 - ts) * fs)), d.shape[0])
        return d[i0:i1].astype(np.float32) * np.float32(conv)

    def view(self, mic):
        """The same open file, reading ``mic`` by default (for calls recorded on another microphone)."""
        import copy
        v = copy.copy(self)
        v.mic = mic
        return v

    def close(self):
        self._f.close()


def find_ks_dir(nwb):
    """Kilosort dir the NWB units came from (``units/kilosort_dir``), or None."""
    with h5py.File(nwb, 'r') as f:
        if 'units/kilosort_dir' not in f or len(f['units/kilosort_dir']) == 0:
            return None
        d = f['units/kilosort_dir'][0]
    return d.decode() if isinstance(d, bytes) else str(d)


# ---------------------------------------------------------------------------
# Call detection
# ---------------------------------------------------------------------------

def envelope_db(audio, channel=None, band=(500.0, 5000.0), hop=0.002, smooth=0.004, chunk_s=300.0):
    """Band-passed RMS envelope in dB (re 1 V), one value per ``hop`` s; read in chunks to save memory.

    Returns (env_db, hop_s) with hop_s the exact frame step (an integer number of samples).
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, sosfiltfilt
    fs = audio.fs(channel=channel)
    nh = max(1, int(round(hop * fs)))
    sos = butter(4, [band[0], min(band[1], 0.45 * fs)], 'bandpass', fs=fs, output='sos')
    T = audio.duration(channel=channel)
    pad = 0.05
    out = []
    t = 0.0
    n_chunk = int(round(chunk_s * fs / nh)) * nh  # whole frames per chunk
    while t < T:
        t_end = min(t + n_chunk / fs, T)
        a = max(t - pad, 0.0)
        x = audio.read(t0=a, t1=min(t_end + pad, T), channel=channel).astype(np.float64)
        y = sosfiltfilt(sos, x) if len(x) > 30 else x
        i0 = int(round((t - a) * fs))
        y = y[i0:i0 + int(round((t_end - t) * fs))]
        n = len(y) // nh
        out.append(np.sqrt((y[:n * nh].reshape(n, nh) ** 2).mean(1)))
        t = t + n_chunk / fs
    env = np.concatenate(out)
    k = max(1, int(round(smooth / (nh / fs))))
    env = np.sqrt(uniform_filter1d(env ** 2, k))
    return (20 * np.log10(env + 1e-12)).astype(np.float32), nh / fs


def noise_floor(env_db, hop_s, block_s=5.0, q=20, smooth_blocks=12):
    """Slowly varying noise floor (dB): ``q``-th percentile per ``block_s`` block, median-smoothed over
    ``smooth_blocks`` blocks, interpolated back to frames."""
    from scipy.ndimage import median_filter
    nb = max(1, int(round(block_s / hop_s)))
    n = len(env_db) // nb
    blocks = np.percentile(env_db[:n * nb].reshape(n, nb), q, axis=1) if n else np.array([np.median(env_db)])
    blocks = median_filter(blocks, size=max(1, smooth_blocks), mode='nearest')
    centers = (np.arange(len(blocks)) + 0.5) * nb
    return np.interp(np.arange(len(env_db)), centers, blocks).astype(np.float32)


def detect_calls(env_db, hop_s, floor, on_db=15.0, off_db=8.0, min_dur=0.015, merge_gap=0.015,
                 max_dur=1.0, name=''):
    """Hysteresis threshold on the envelope.

    A call is a stretch above ``floor + off_db`` that reaches ``floor + on_db`` somewhere; stretches
    separated by less than ``merge_gap`` are merged, then calls shorter than ``min_dur`` are dropped
    and calls longer than ``max_dur`` are kept but flagged (``too_long``; usually song or cage noise).
    """
    above = env_db > floor + off_db
    e = np.diff(np.r_[0, above.astype(np.int8), 0])
    s, t = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
    if len(s) == 0:
        return pd.DataFrame(columns=['site', 'call_id', 'start', 'stop', 'dur', 'peak_db', 'too_long'])
    # merge short gaps
    g = int(round(merge_gap / hop_s))
    keep = np.r_[True, (s[1:] - t[:-1]) > g]
    s = s[keep]
    t = t[np.r_[keep[1:], True]]
    peak = np.array([env_db[a:b].max() - np.median(floor[a:b]) for a, b in zip(s, t)])
    ok = (peak >= on_db) & ((t - s) * hop_s >= min_dur)
    s, t, peak = s[ok], t[ok], peak[ok]
    df = pd.DataFrame(dict(start=s * hop_s, stop=t * hop_s, peak_db=peak))
    df['dur'] = df.stop - df.start
    df['too_long'] = df.dur > max_dur
    df.insert(0, 'call_id', np.arange(len(df)))
    df.insert(0, 'site', name)
    return df[['site', 'call_id', 'start', 'stop', 'dur', 'peak_db', 'too_long']]


def add_gaps(calls):
    """``gap_before`` / ``gap_after``: silence (s) to the previous / next call (NaN at the ends)."""
    calls = calls.sort_values('start').reset_index(drop=True)
    gap = calls.start.values[1:] - calls.stop.values[:-1]
    calls['gap_before'] = np.r_[np.nan, gap]
    calls['gap_after'] = np.r_[gap, np.nan]
    return calls


def add_bouts(calls, max_gap=0.5):
    """``bout`` id (a gap > ``max_gap`` starts a new bout), ``pos_in_bout`` and ``bout_len``."""
    calls = add_gaps(calls)
    new = ~(calls.gap_before.values <= max_gap)
    calls['bout'] = np.cumsum(new) - 1
    calls['pos_in_bout'] = calls.groupby('bout').cumcount()
    calls['bout_len'] = calls.groupby('bout').call_id.transform('size')
    return calls


def call_features(calls, audio, other_mics=(), band=(300.0, 5000.0)):
    """Per-call acoustic summary: spectral centroid, peak frequency, Wiener entropy (flatness; ~0 for
    clicks / broadband noise is high, harmonic calls low) and peak level on other microphones.
    """
    fs = audio.fs()
    cen, pk, flat = [], [], []
    lvl = {m: [] for m in other_mics}
    for r in calls.itertuples():
        x = audio.read(t0=r.start, t1=r.stop)
        x = x - x.mean() if len(x) else x
        n = max(len(x), 64)
        P = np.abs(np.fft.rfft(x * np.hanning(len(x)), n)) ** 2 if len(x) else np.zeros(n // 2 + 1)
        f = np.fft.rfftfreq(n, 1 / fs)
        m = (f >= band[0]) & (f <= band[1])
        Pm, fm = P[m] + 1e-30, f[m]
        cen.append(float((Pm * fm).sum() / Pm.sum()))
        pk.append(float(fm[np.argmax(Pm)]))
        flat.append(float(np.exp(np.mean(np.log(Pm))) / np.mean(Pm)))
        for mic in other_mics:
            y = audio.read(t0=r.start, t1=r.stop, channel=mic)
            lvl[mic].append(float(20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)) if len(y) else np.nan)
    calls = calls.copy()
    calls['centroid_hz'], calls['peak_hz'], calls['flatness'] = cen, pk, flat
    for mic in other_mics:
        calls['rms_db_' + mic] = lvl[mic]
    return calls


# ---------------------------------------------------------------------------
# Calls of several birds, each on its own microphone
# ---------------------------------------------------------------------------

def assign_callers(calls, callers):
    """Keep the soundsep segments on the channels in ``callers`` and say whose they are.

    callers: {key: dict(bird=..., channel=soundsep source channel, mic=acquisition name)}, e.g.
    {'F': dict(bird='Kiwi62-f', channel=0, mic='mic_female'), 'M': dict(bird='Rose75m', channel=2,
    mic='mic_male')}. Adds ``grp`` (the key), ``caller`` (bird) and ``mic``; segments on any other
    channel are dropped.
    """
    by_ch = {int(c['channel']): k for k, c in callers.items()}
    calls = calls[calls.ss_channel.isin(list(by_ch))].copy()
    calls['grp'] = calls.ss_channel.map(by_ch)
    calls['caller'] = calls.grp.map({k: c['bird'] for k, c in callers.items()})
    calls['mic'] = calls.grp.map({k: c['mic'] for k, c in callers.items()})
    return calls.sort_values('start').reset_index(drop=True)


def _by_mic(calls, audio):
    """(row positions, audio reading that microphone) per ``calls.mic`` (one group on audio.mic if absent)."""
    if 'mic' not in calls:
        return [(np.arange(len(calls)), audio)]
    mic = calls.mic.fillna(audio.mic).values
    return [(np.flatnonzero(mic == m), audio.view(m)) for m in pd.unique(mic)]


def compute_specs(calls, audio, p, mode='pad', progress=True):
    """``motifs.compute_specs`` with each call read from its own microphone (``calls.mic``)."""
    out = None
    for idx, a in _by_mic(calls, audio):
        S = M.compute_specs(calls.iloc[idx], a, p, mode, progress=progress)
        if out is None:
            out = np.zeros((len(calls),) + S.shape[1:], S.dtype)
        out[idx] = S
    return out


def call_features_by_mic(calls, audio, mics=(), band=(300.0, 5000.0)):
    """``call_features`` measured on each call's own microphone, plus its level on every mic in ``mics``."""
    parts = [call_features(calls.iloc[idx], a, mics, band) for idx, a in _by_mic(calls, audio)]
    return pd.concat(parts).loc[calls.index]


def read_call(audio, row, pad=0.02):
    """Audio of one call (a row with start / stop and optionally mic), with ``pad`` s around it."""
    mic = getattr(row, 'mic', None)
    return audio.read(t0=row.start - pad, t1=row.stop + pad, channel=mic if isinstance(mic, str) else None)


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

def load_units(ks_dir, label='good', times='spike_times_ni_sec.npy'):
    """{cluster_id: sorted spike times (s, NI clock)} for clusters with phy label ``label``, plus a table.

    Labels come from ``cluster_group.tsv`` (written by phy on save). Before any phy save that file holds
    Kilosort's own labels (column ``KSLabel``); ``info.attrs['curated']`` says which it was.
    ``label=None`` keeps every non-noise cluster.
    """
    cg = pd.read_csv(os.path.join(ks_dir, 'cluster_group.tsv'), sep='\t')
    col = 'group' if 'group' in cg.columns else [c for c in cg.columns if c != 'cluster_id'][0]
    curated = col == 'group'
    sel = (cg[col] != 'noise') if label is None else (cg[col] == label)
    ids = cg.loc[sel, 'cluster_id'].astype(int).values
    st = np.load(os.path.join(ks_dir, times)).ravel()
    sc = np.load(os.path.join(ks_dir, 'spike_clusters.npy')).ravel()
    if len(st) != len(sc):
        raise ValueError('%s and spike_clusters.npy differ in length (%d vs %d): re-run the NI alignment'
                         % (times, len(st), len(sc)))
    pos_p = os.path.join(ks_dir, 'spike_positions.npy')
    pos = np.load(pos_p) if os.path.exists(pos_p) else None
    keep = np.isin(sc, ids)
    order = np.flatnonzero(keep)[np.argsort(sc[keep], kind='stable')]
    sck = sc[order]
    a, b = np.searchsorted(sck, ids), np.searchsorted(sck, ids, side='right')
    units, rows = {}, []
    for c, i0, i1 in zip(ids, a, b):
        idx = order[i0:i1]
        units[int(c)] = np.sort(st[idx])
        row = dict(cluster_id=int(c), group=cg.set_index('cluster_id')[col].get(c), n_spikes=int(i1 - i0))
        if pos is not None and len(idx):
            row['x_um'], row['y_um'] = float(np.mean(pos[idx, 0])), float(np.mean(pos[idx, 1]))
        rows.append(row)
    info = pd.DataFrame(rows)
    info_p = os.path.join(ks_dir, 'cluster_info.tsv')  # phy's table (ch, depth, sh, fr...) when saved
    if os.path.exists(info_p):
        ci = pd.read_csv(info_p, sep='\t')
        extra = [c for c in ('ch', 'depth', 'sh', 'fr', 'Amplitude', 'ContamPct') if c in ci.columns]
        info = info.merge(ci[['cluster_id'] + extra], on='cluster_id', how='left')
    info.attrs['curated'] = curated
    return units, info


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------

def silent_windows(calls, t_max, win, n=500, min_gap=1.0, rng=None):
    """Start times of ``n`` random windows of length ``win`` lying at least ``min_gap`` s from any call."""
    rng = np.random.default_rng(rng)
    s = np.sort(calls.start.values) - min_gap
    e = np.sort(calls.stop.values) + min_gap
    free, cur = [], 0.0
    for a, b in zip(s, e):
        if a > cur:
            free.append((cur, a))
        cur = max(cur, b)
    if cur < t_max:
        free.append((cur, t_max))
    free = [(a, b - win) for a, b in free if b - a > win]
    if not free:
        return np.array([])
    a, b = np.array(free).T
    w = (b - a) / (b - a).sum()
    k = rng.choice(len(a), n, p=w)
    return a[k] + rng.random(n) * (b[k] - a[k])


def counts_in(spikes, t0, t1):
    return np.searchsorted(spikes, t1) - np.searchsorted(spikes, t0)


def local_response_test(spikes, onsets, resp, base):
    """Rate in ``resp`` vs rate in ``base`` (both s re onset) on the *same* calls, paired.

    Windows of equal length: Wilcoxon signed-rank. Unequal lengths: t-test on the paired rate
    differences. The signed-rank test is not valid there: with few spikes per window the rate
    differences are skewed even when the rates are equal, and it flags up to 95% of unchanged units.

    Comparing each call with its own pre-call window removes slow state changes (the birds call in
    bouts, during which firing can be higher overall). Returns dict(rate, base_rate, delta (Hz),
    z (delta / sd of the paired differences), p (two-sided)).
    """
    from scipy.stats import ttest_1samp, wilcoxon
    r = counts_in(spikes, onsets + resp[0], onsets + resp[1]) / (resp[1] - resp[0])
    b = counts_in(spikes, onsets + base[0], onsets + base[1]) / (base[1] - base[0])
    d = r - b
    if len(d) < 2:
        return dict(rate=np.nan, base_rate=np.nan, delta=np.nan, z=np.nan, p=np.nan)
    if not np.any(d != 0):
        p = 1.0
    elif np.isclose(resp[1] - resp[0], base[1] - base[0]):
        p = wilcoxon(d).pvalue
    else:
        p = ttest_1samp(d, 0).pvalue if d.std() > 0 else 1.0
    return dict(rate=r.mean(), base_rate=b.mean(), delta=d.mean(), z=d.mean() / (d.std() + 1e-9), p=p)


def precall_scan(units, calls, types, base=(-0.6, -0.35), wins=((-0.2, -0.1), (-0.1, -0.05), (-0.05, 0.0)),
                 iso_gap=0.6):
    """Firing before call onset vs an earlier baseline on the same calls (paired, ``local_response_test``), per unit x call
    type x pre-onset window, for all calls and for isolated calls (``gap_before`` > ``iso_gap``, so the
    window holds no other detected call). BH-FDR ``q`` is computed separately for all / isolated.

    Returns a long table (type, isolated, n, unit, win, base, rate, delta, p, q).
    """
    rows = []
    for l in types:
        g = calls[calls.label == l]
        for iso in (False, True):
            on = (g[g.gap_before > iso_gap] if iso else g).start.values
            if len(on) < 5:
                continue
            for cid, sp in units.items():
                b = counts_in(sp, on + base[0], on + base[1]) / (base[1] - base[0])
                for w in wins:
                    s = local_response_test(sp, on, w, base)
                    rows.append(dict(type=l, isolated=iso, n=len(on), unit=cid, win='%+.2f..%+.2f' % w,
                                     base=b.mean(), rate=s['rate'], delta=s['delta'], p=s['p']))
    df = pd.DataFrame(rows)
    df['q'] = np.nan
    for _, g in df.groupby('isolated'):
        df.loc[g.index, 'q'] = M.bh_fdr(g.p.values)
    return df


def reliability(B, sigma_bins=2.0, n_shuffle=500, rng=None):
    """Split-half PSTH correlation vs a circular-shift null (as ``motifs.reliability_test``), with the
    p-value from a normal fit to the null (one-sided), so it is not floored at 1 / (n_shuffle + 1)
    and survives FDR over thousands of unit x type tests. Returns (r, p, null_mean, null_sd)."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.stats import norm
    rng = np.random.default_rng(rng)
    S = gaussian_filter1d(B, sigma_bins, axis=-1, mode='wrap') if sigma_bins > 0 else B
    r = M.split_half_corr(S)
    if not np.isfinite(r):
        return r, 1.0, np.nan, np.nan
    n, m = S.shape
    cols, rows = np.arange(m), np.arange(n)[:, None]
    null = np.empty(n_shuffle)
    for k in range(n_shuffle):
        null[k] = M.split_half_corr(S[rows, (cols[None] + rng.integers(0, m, n)[:, None]) % m])
    mu, sd = np.nanmean(null), np.nanstd(null)
    return r, float(norm.sf((r - mu) / (sd + 1e-12))), mu, sd


def response_test(spikes, onsets, resp, base_starts):
    """Rate in ``resp`` (s re onset) per call vs rate in silent windows of the same length.

    Returns dict(rate, base_rate, delta (Hz), z (delta / base sd), p (two-sided Mann-Whitney)).
    """
    from scipy.stats import mannwhitneyu
    L = resp[1] - resp[0]
    r = counts_in(spikes, onsets + resp[0], onsets + resp[1]) / L
    b = counts_in(spikes, base_starts, base_starts + L) / L
    if len(r) < 2 or len(b) < 2:
        return dict(rate=np.nan, base_rate=np.nan, delta=np.nan, z=np.nan, p=np.nan)
    p = mannwhitneyu(r, b, alternative='two-sided').pvalue if (r.std() > 0 or b.std() > 0 or r.mean() != b.mean()) else 1.0
    return dict(rate=r.mean(), base_rate=b.mean(), delta=r.mean() - b.mean(),
                z=(r.mean() - b.mean()) / (b.std() + 1e-9), p=p)


# ---------------------------------------------------------------------------
# soundsep segments (intervals/soundsep_segments) <-> calls
# ---------------------------------------------------------------------------
SS_TABLE = 'intervals/soundsep_segments'
_SS_COLS = ('start_time', 'stop_time', 'source_name', 'source_channel', 'tags', 'coords')


def _ss_mic_rate(f):
    """Rate of the microphone soundsep opens (acquisition/audio, else the first series)."""
    acq = f['acquisition']
    mic = 'audio' if 'audio' in acq else sorted(acq)[0]
    return mic, float(acq[mic]['starting_time'].attrs['rate'])


def _ss_time_scale(f):
    """Factor taking stored soundsep times to true seconds. soundsep now writes true seconds and marks
    the table with a 'sampling_rate' attribute; older versions stored sample / int(rate)."""
    _, rate = _ss_mic_rate(f)
    if SS_TABLE in f and 'sampling_rate' not in f[SS_TABLE].attrs and rate != int(rate):
        return int(rate) / rate
    return 1.0


def read_soundsep_table(nwb_path):
    """The soundsep segment table as a DataFrame (true seconds): ss_id, start, stop, source,
    channel, tags (list), coords (JSON string). Empty if there is none."""
    import json
    with h5py.File(nwb_path, 'r') as f:
        if SS_TABLE not in f:
            return pd.DataFrame(columns=['ss_id', 'start', 'stop', 'source', 'channel', 'tags', 'coords'])
        g, k = f[SS_TABLE], _ss_time_scale(f)
        dec = lambda a: [x.decode() if isinstance(x, bytes) else str(x) for x in a]
        return pd.DataFrame(dict(
            ss_id=g['id'][:].astype(int), start=g['start_time'][:] * k, stop=g['stop_time'][:] * k,
            source=dec(g['source_name'][:]), channel=g['source_channel'][:].astype(int),
            tags=[json.loads(t or '[]') for t in dec(g['tags'][:])], coords=dec(g['coords'][:])))


def soundsep_segments(nwb_path, sources=None, exclude_sources=('auto_calls',), name=''):
    """soundsep segments as a call table (site, call_id, start, stop, dur, ss_source, ss_channel, ss_tags), sorted
    by onset; call_id is the soundsep SegmentID. sources: keep only these soundsep sources (None = all
    but exclude_sources)."""
    t = read_soundsep_table(nwb_path)
    if sources is not None:
        t = t[t.source.isin(sources)]
    elif exclude_sources:
        t = t[~t.source.isin(exclude_sources)]
    t = t.sort_values('start').reset_index(drop=True)
    return pd.DataFrame(dict(site=name, call_id=t.ss_id.values, start=t.start.values, stop=t.stop.values,
                             dur=(t.stop - t.start).values, ss_source=t.source.values,
                             ss_channel=t.channel.values.astype(int),
                             ss_tags=[','.join(x) for x in t.tags]))


def peak_above_floor(calls, env_db, hop_s, floor):
    """Peak envelope level (dB above the noise floor) inside each call."""
    rel = env_db - floor
    out = np.full(len(calls), np.nan)
    for i, (a, b) in enumerate(zip(calls.start.values, calls.stop.values)):
        i0, i1 = int(a / hop_s), max(int(np.ceil(b / hop_s)), int(a / hop_s) + 1)
        if i0 < len(rel):
            out[i] = rel[i0:i1].max()
    return out


def write_soundsep_tags(nwb_path, calls, call_types=None, add_missing=False, source='auto_calls',
                        skip=('x',), match='overlap', replace_tags=False, backup=True):
    """Put call labels into soundsep's segment table as tags.

    match='id': calls.call_id are soundsep SegmentIDs (calls made from the soundsep segments); each
    segment gets its call's label. match='overlap': each segment gets the labels of the calls it
    overlaps. Labels in `skip` are ignored. replace_tags drops existing tags first (else they are
    kept). With add_missing, calls of `call_types` that no segment overlaps are added as new segments
    on `source` (channel 0) tagged with their label and 'auto'. Times are true seconds, with the
    table's 'sampling_rate' attribute set as soundsep (>= true-rate fix) writes it.
    """
    import json
    import shutil
    from ..pipeline.hq_audio import write_soundsep_view
    with h5py.File(nwb_path, 'r') as f:
        _, rate = _ss_mic_rate(f)
        if SS_TABLE in f:
            extra = set(f[SS_TABLE]) - set(_SS_COLS) - {'id'}
            if extra:
                raise ValueError('soundsep table has extra columns %s; not rewriting it' % sorted(extra))
    old = read_soundsep_table(nwb_path)
    calls_all = calls
    calls = calls[~calls.label.astype(str).isin(skip)]
    cs, ce, cl = calls.start.values, calls.stop.values, calls.label.astype(str).values
    all_ids = set(calls_all.call_id.astype(int)) if match == 'id' else set()   # incl. skipped labels
    by_id = dict(zip(calls.call_id.astype(int), cl)) if match == 'id' else None
    rows, covered, n_tagged = [], np.zeros(len(calls), bool), 0
    for r in old.itertuples():
        m = (cs < r.stop) & (ce > r.start)
        covered |= m
        new = ({by_id[r.ss_id]} if r.ss_id in by_id else set()) if match == 'id' else set(cl[m])
        # replace_tags only touches segments that were part of `calls`
        mine = (r.ss_id in all_ids) if match == 'id' else bool(m.any())
        tags = new | (set() if (replace_tags and mine) else set(r.tags))
        n_tagged += bool(new)
        rows.append(dict(start=r.start, stop=r.stop, id=r.ss_id, tags=tags, source=r.source,
                         channel=r.channel, coords=r.coords))
    nxt = (max(r['id'] for r in rows) + 1) if rows else 0
    added = 0
    if add_missing:
        for j in np.where(~covered & np.isin(cl, list(call_types)))[0]:
            rows.append(dict(start=cs[j], stop=ce[j], id=nxt, tags={cl[j], 'auto'}, source=source,
                             channel=0, coords='null'))
            nxt += 1; added += 1
    rows.sort(key=lambda r: r['start'])
    if backup:
        bak = nwb_path + '.bak'
        if not os.path.exists(bak):
            shutil.copy2(nwb_path, bak)
    with h5py.File(nwb_path, 'a') as f:
        if SS_TABLE in f:
            del f[SS_TABLE]
    write_soundsep_view(nwb_path, [(r['start'], r['stop'], r['id'], r['tags']) for r in rows], source_name='',
                        source_channel=0)
    with h5py.File(nwb_path, 'a') as f:
        g = f[SS_TABLE]
        g['source_name'][...] = np.array([r['source'].encode() for r in rows], 'S256')
        g['source_channel'][...] = np.array([r['channel'] for r in rows], np.int32)
        g['coords'][...] = np.array([r['coords'].encode() for r in rows], 'S1024')
        g.attrs['sampling_rate'] = rate   # times are true seconds
    return dict(n_existing=len(old), n_tagged=n_tagged, n_added=added, n_total=len(rows))
