"""Syllable clustering, motif discovery and motif-locked neural responses.

Shared code for the notebooks in ``notebooks/motifs/``:

1. ``01_syllable_clustering``  spectrogram per hand-made soundsep segment -> UMAP -> HDBSCAN,
                                then manual merging of clusters.
2. ``02_motif_discovery``      bouts, transition matrix, n-gram counts, motif instances.
3. ``03_motif_responses``      motif-locked (time-warped) rasters of phy "good" units,
                                reliability vs shuffle, feedback vs catch comparison.

Data conventions (as written by the songephys pipeline):

- the site NWB is ``<site>/<site>.nwb``; segments are ``intervals/audio_hq_segments`` when present,
  else ``intervals/soundsep_segments``; microphone audio is ``acquisition/audio_hq`` (FeedbackPlease
  mic, 100 kHz, aligned to Intan time) when present, else ``acquisition/audio`` (channel 1 =
  microphone, channel 0 = speaker copy; the speaker is always read from here),
  TTLs are ``acquisition/ttl_events`` (``Match`` = online target detection,
  ``Feedback`` = feedback delivered, ~52 ms), stimulation bouts are ``intervals/stim_bouts``.
- spikes come from the Kilosort dir: ``spike_times.npy`` / ``spike_clusters.npy`` (both
  updated by phy on save) and phy's own labels in ``cluster_group.tsv`` (not KSLabel).
- NWB time 0 == Kilosort sample 0 (same binary), so ``t = sample / sample_rate``.
"""
import glob
import json
import os
import re
from collections import Counter
from dataclasses import dataclass

import h5py
import numpy as np
import pandas as pd

MIC_CHANNEL = 1
SPEAKER_CHANNEL = 0
HQ_AUDIO = 'acquisition/audio_hq'
HQ_SEGMENTS = 'intervals/audio_hq_segments'
SS_SEGMENTS = 'intervals/soundsep_segments'


# ---------------------------------------------------------------------------
# Sites and loading
# ---------------------------------------------------------------------------

@dataclass
class Site:
    name: str
    dir: str
    nwb: str
    ks_dir: str
    fs_audio: float = 30000.0       # Intan audio (acquisition/audio)
    fs_spikes: float = 30000.0
    segments: str = SS_SEGMENTS     # segment table read by load_segments
    hq_audio: bool = False          # use acquisition/audio_hq for the microphone
    fs_hq: float = None

    def __repr__(self):
        return 'Site(%s, ks=%s, segments=%s, audio=%s)' % (
            self.name, os.path.basename(self.ks_dir) if self.ks_dir else None,
            self.segments.split('/')[-1], 'audio_hq' if self.hq_audio else 'audio')


def _segment_table(f, prefer_hq=True):
    """Segment table to use: audio_hq_segments if present (and preferred), else soundsep_segments."""
    order = [HQ_SEGMENTS, SS_SEGMENTS] if prefer_hq else [SS_SEGMENTS, HQ_SEGMENTS]
    for t in order:
        if t in f and len(f[t + '/id']) > 0:
            return t
    return None


def _pick_ks_dir(site_dir):
    """Most recently curated Kilosort dir (newest cluster_group.tsv) that has spikes."""
    cands = []
    for d in glob.glob(os.path.join(site_dir, 'ks*')):
        cg = os.path.join(d, 'cluster_group.tsv')
        if os.path.isdir(d) and os.path.exists(os.path.join(d, 'spike_times.npy')) and os.path.exists(cg):
            cands.append((os.path.getmtime(cg), d))
    return max(cands)[1] if cands else None


def find_sites(root, ks_override=None, require_segments=True, verbose=True, only=None, prefer_hq=True):
    """All sites under ``root`` whose NWB has segments.

    With ``prefer_hq`` (default) segments come from ``intervals/audio_hq_segments`` and microphone
    audio from ``acquisition/audio_hq`` whenever the NWB has them; otherwise (or with
    ``prefer_hq=False``) from ``intervals/soundsep_segments`` and the Intan microphone.
    ``ks_override``: {site_name: ks dir name or path} to choose a sort by hand; otherwise the
    sort with the most recently saved phy labels is used. ``only``: list of site names to keep.
    """
    ks_override = ks_override or {}
    sites = []
    for d in sorted(glob.glob(os.path.join(root, '*'))):
        name = os.path.basename(d)
        if only is not None and name not in only:
            continue
        nwb = os.path.join(d, name + '.nwb')
        if not os.path.exists(nwb):
            continue
        with h5py.File(nwb, 'r') as f:
            seg_table = _segment_table(f, prefer_hq)
            # no acquisition/audio: an audio-only NWB (FeedbackPlease without Intan), audio_hq is all there is
            fs_a = float(f['acquisition/audio/starting_time'].attrs['rate']) if 'acquisition/audio' in f else None
            hq = bool((prefer_hq or fs_a is None) and HQ_AUDIO in f)
            fs_hq = float(f[HQ_AUDIO + '/starting_time'].attrs['rate']) if hq else None
        if require_segments and seg_table is None:
            if verbose:
                print('skip %s: no segments' % name)
            continue
        ks = ks_override.get(name)
        if ks is not None and not os.path.isabs(ks):
            ks = os.path.join(d, ks)
        ks = ks or _pick_ks_dir(d)
        fs_sp = 30000.0
        if ks and os.path.exists(os.path.join(ks, 'params.py')):
            m = re.search(r'sample_rate\s*=\s*([\d.]+)', open(os.path.join(ks, 'params.py')).read())
            fs_sp = float(m.group(1)) if m else fs_sp
        site = Site(name, d, nwb, ks, fs_a, fs_sp, seg_table or SS_SEGMENTS, hq, fs_hq)
        sites.append(site)
        if verbose:
            print('%-45s ks=%s  segments=%s  audio=%s' % (
                name, os.path.basename(ks) if ks else None, site.segments.split('/')[-1],
                'audio_hq (%.0f kHz)' % (fs_hq / 1000) if hq else 'audio (Intan mic)'))
    if only is not None and len(sites) != len(only):
        raise ValueError('sites not found (or without segments): %s' % sorted(set(only) - {s.name for s in sites}))
    return sites


def _dec(a):
    return np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)


def load_segments(site):
    """Hand-made segments from ``site.segments``, one row per syllable, sorted by onset.

    ``seg_id`` is ``segment_id`` for audio_hq_segments and the row id for soundsep_segments.
    """
    with h5py.File(site.nwb, 'r') as f:
        g = f[site.segments]
        if site.segments == HQ_SEGMENTS:
            ids = g['segment_id'][:] if 'segment_id' in g else g['id'][:]
            src = np.full(len(ids), 'audio_hq', dtype=object)
        else:
            ids = g['id'][:]
            src = _dec(g['source_name'][:]) if 'source_name' in g else np.full(len(ids), '', dtype=object)
        df = pd.DataFrame(dict(seg_id=ids, start=g['start_time'][:], stop=g['stop_time'][:], source=src))
    df.insert(0, 'site', site.name)
    df['dur'] = df.stop - df.start
    return df.sort_values('start').reset_index(drop=True)


def load_ttl(site, names=None):
    with h5py.File(site.nwb, 'r') as f:
        g = f['acquisition/ttl_events']
        df = pd.DataFrame(dict(name=_dec(g['ttl_name'][:]), time=g['timestamp'][:], duration=g['duration'][:]))
    if names is not None:
        df = df[df.name.isin([names] if isinstance(names, str) else names)]
    return df.sort_values('time').reset_index(drop=True)


def load_stim_bouts(site):
    with h5py.File(site.nwb, 'r') as f:
        if 'intervals/stim_bouts' not in f:
            return pd.DataFrame(columns=['start', 'stop'])
        g = f['intervals/stim_bouts']
        return pd.DataFrame(dict(start=g['start_time'][:], stop=g['stop_time'][:]))


def in_intervals(t, starts, stops, pad_before=0.0, pad_after=0.0):
    """Boolean per t: inside any [start - pad_before, stop + pad_after]."""
    t = np.asarray(t, float)
    out = np.zeros(len(t), bool)
    for a, b in zip(starts, stops):
        out |= (t >= a - pad_before) & (t <= b + pad_after)
    return out


class AudioReader:
    """Keeps the site NWBs open; ``read(site_name, t0, t1)`` -> float32 microphone audio.

    Sites with ``hq_audio`` are read from ``acquisition/audio_hq`` (100 kHz, volts, zeros between
    song files); others from the Intan microphone channel. The speaker channel always comes from
    the Intan audio. ``fs(site, channel)`` gives the matching sample rate.
    """

    def __init__(self, sites):
        self.sites = {s.name: s for s in sites}
        self._f = {}

    def _file(self, name):
        if name not in self._f:
            # 64 MB chunk cache: audio_hq is gzip'd in 1 s chunks, neighbouring syllables share them
            self._f[name] = h5py.File(self.sites[name].nwb, 'r', rdcc_nbytes=64 * 1024 ** 2)
        return self._f[name]

    def _data(self, name):
        """Intan audio dataset (samples x channels)."""
        return self._file(name)['acquisition/audio/data']

    def uses_hq(self, name, channel=MIC_CHANNEL):
        return bool(self.sites[name].hq_audio) and channel == MIC_CHANNEL

    def source(self, name, channel=MIC_CHANNEL):
        return 'audio_hq' if self.uses_hq(name, channel) else 'audio[%d]' % channel

    def fs(self, name, channel=MIC_CHANNEL):
        return self.sites[name].fs_hq if self.uses_hq(name, channel) else self.sites[name].fs_audio

    def duration(self, name):
        """Length of the recording (s), from the Intan audio (audio_hq if there is none)."""
        if self.sites[name].fs_audio is None:
            return self._file(name)[HQ_AUDIO + '/data'].shape[0] / self.sites[name].fs_hq
        return self._data(name).shape[0] / self.sites[name].fs_audio

    def read(self, name, t0, t1, channel=MIC_CHANNEL):
        if self.uses_hq(name, channel):
            g = self._file(name)[HQ_AUDIO]
            d, fs = g['data'], self.sites[name].fs_hq
            ts = float(g['starting_time'][()])
            i0 = max(int(round((t0 - ts) * fs)), 0)
            i1 = min(int(round((t1 - ts) * fs)), d.shape[0])
            return d[i0:i1].astype(np.float32)
        d, fs = self._data(name), self.sites[name].fs_audio
        i0, i1 = max(int(round(t0 * fs)), 0), min(int(round(t1 * fs)), d.shape[0])
        return d[i0:i1, channel].astype(np.float32)

    def close(self):
        for f in self._f.values():
            f.close()
        self._f = {}


def load_good_units(site, label='good', label_file='cluster_group.tsv'):
    """{cluster_id: spike times (s)} for clusters labelled ``label`` in ``label_file`` (a phy tsv in the
    Kilosort dir; default = phy's own labels) + a cluster_info table."""
    ks = site.ks_dir
    cg = pd.read_csv(os.path.join(ks, label_file), sep='\t')
    col = 'group' if 'group' in cg.columns else [c for c in cg.columns if c != 'cluster_id'][0]
    ids = cg.loc[cg[col] == label, 'cluster_id'].astype(int).values
    st = np.load(os.path.join(ks, 'spike_times.npy')).ravel()
    sc = np.load(os.path.join(ks, 'spike_clusters.npy')).ravel()
    keep = np.isin(sc, ids)
    st, sc = st[keep] / site.fs_spikes, sc[keep]
    order = np.argsort(sc, kind='stable')
    st, sc = st[order], sc[order]
    bounds = np.searchsorted(sc, ids)
    ends = np.searchsorted(sc, ids, side='right')
    units = {int(c): np.sort(st[a:b]) for c, a, b in zip(ids, bounds, ends)}
    info_p = os.path.join(ks, 'cluster_info.tsv')
    info = pd.read_csv(info_p, sep='\t') if os.path.exists(info_p) else pd.DataFrame({'cluster_id': ids})
    info = info[info.cluster_id.isin(ids)].copy()
    info['n_spikes_loaded'] = info.cluster_id.map({c: len(v) for c, v in units.items()})
    info.insert(0, 'site', site.name)
    return units, info.reset_index(drop=True)


def unit_waveforms(site, units, cache=None, n_spikes=200, pre=0.001, post=0.002, hp=300.0, uv_per_bit=0.195, seed=0):
    """Probe position and mean raw spike waveform (peak channel) per unit, for depth / spike-shape plots.

    Averages ``n_spikes`` random spikes from the sorted binary (high-passed, common median removed) rather than
    using Kilosort's templates, which are whitened and so distort spike width. ``units`` = {cluster_id: times (s)}.
    Returns (table, waveforms (unit x sample, uV), t (ms)); table columns: unit, x, y (um, probe coordinates, as in
    channel_positions.npy), amp_uv, trough_to_peak, half_width (ms), positive (largest phase is positive).
    ``cache``: npz path, reused only if it was made from the same units and spike counts with the same settings.
    """
    from scipy.signal import butter, sosfiltfilt
    ks, fs = site.ks_dir, site.fs_spikes
    ids = np.array(sorted(units), dtype=int)
    n = np.array([len(units[c]) for c in ids])
    settings = np.array([n_spikes, pre, post, hp, uv_per_bit, seed, fs], float)
    if cache and os.path.exists(cache):
        z = np.load(cache)
        if (np.array_equal(z['ids'], ids) and np.array_equal(z['n'], n) and np.array_equal(z['settings'], settings)
                and str(z['ks']) == str(ks)):
            return _waveform_table(ids, z['wf'], z['t'], z['xy']), z['wf'], z['t']
    params = {}
    with open(os.path.join(ks, 'params.py')) as f:
        exec(f.read(), params)
    path = params['dat_path']
    path = path[0] if isinstance(path, (list, tuple)) else path
    path = path if os.path.isabs(path) else os.path.join(ks, path)
    dat = np.memmap(path, params['dtype'], 'r', offset=params.get('offset', 0)).reshape(-1, params['n_channels_dat'])
    cols = np.load(os.path.join(ks, 'channel_map.npy')).ravel().astype(int)
    pos = np.load(os.path.join(ks, 'channel_positions.npy'))
    a, b, pad = int(pre * fs), int(post * fs), int(0.003 * fs)
    sos = butter(3, hp, 'highpass', fs=fs, output='sos')
    rng = np.random.default_rng(seed)
    wf, xy = np.full((len(ids), a + b), np.nan), np.full((len(ids), 2), np.nan)
    for i, c in enumerate(ids):
        st = np.round(np.asarray(units[c]) * fs).astype(np.int64)
        st = st[(st > a + pad) & (st < len(dat) - b - pad)]
        if not len(st):
            continue
        st = np.sort(rng.choice(st, min(n_spikes, len(st)), replace=False))
        X = np.stack([dat[k - a - pad:k + b + pad] for k in st])[:, :, cols].astype(np.float32) * uv_per_bit
        X = sosfiltfilt(sos, X, axis=1)[:, pad:pad + a + b]
        m = (X - np.median(X, axis=2, keepdims=True)).mean(0)
        ptp = np.ptp(m, axis=0)
        pk = ptp.argmax()
        w = np.where(ptp > 0.3 * ptp[pk], ptp, 0) * (np.hypot(*(pos - pos[pk]).T) <= 60)
        wf[i], xy[i] = m[:, pk], (w[:, None] * pos).sum(0) / w.sum()   # amplitude-weighted position near the peak
    t = (np.arange(a + b) - a) / fs * 1000
    if cache:
        np.savez(cache, ids=ids, n=n, settings=settings, ks=str(ks), wf=wf, t=t, xy=xy)
    return _waveform_table(ids, wf, t, xy), wf, t


def _waveform_table(ids, wf, t, xy, up=10):
    from scipy.interpolate import interp1d
    tu = np.linspace(t[0], t[-1], (len(t) - 1) * up + 1)
    dt = tu[1] - tu[0]
    rows = []
    for c, w, (x, y) in zip(ids, wf, xy):
        r = dict(unit=int(c), x=x, y=y, amp_uv=np.nan, trough_to_peak=np.nan, half_width=np.nan, positive=False)
        if np.isfinite(w).all():
            u = interp1d(t, w, kind='cubic')(tu)
            r.update(amp_uv=np.ptp(u), positive=bool(u.max() > -u.min()))
            k = int(u.argmin())
            below = u < u[k] / 2
            lo = k - np.argmin(below[:k + 1][::-1]) if not below[:k + 1].all() else 0
            hi = k + np.argmin(below[k:]) if not below[k:].all() else len(u)
            r.update(trough_to_peak=(u[k:].argmax()) * dt, half_width=(hi - lo - 1) * dt)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Spectrograms
# ---------------------------------------------------------------------------

@dataclass
class SpecParams:
    """Spectrogram settings in seconds, so 30 kHz (Intan) and 100 kHz (audio_hq) audio give the same
    frames; ``n_fft(fs)`` / ``hop_samples(fs)`` convert for a given sample rate.

    ``freq_scale``: 'mel' (``n_mels`` bands), 'linear' (every FFT bin between fmin and fmax:
    1/win = 58.6 Hz bins, ~198 rows for 400-12000 Hz), or 'auto' = linear for audio_hq, mel for
    the Intan mic (keeps earlier Intan-only results unchanged). Frequency spacing is set by the
    window length, not the sample rate; a longer ``win`` gives finer bins but smears time.
    """
    win: float = 512 / 30000.0  # s, FFT window (~17 ms)
    hop: float = 0.004      # s per frame
    n_mels: int = 48
    freq_scale: str = 'auto'
    fmin: float = 400.0
    fmax: float = 12000.0
    dyn_range: float = 50.0  # dB kept below each syllable's peak
    pre: float = 0.005      # s of audio kept before the segment onset
    post: float = 0.005     # s after the offset
    max_dur: float = 0.30   # window length for 'pad' mode (longer syllables are cut)
    n_frames_stretch: int = 40  # frames per syllable in 'stretch' mode

    def n_fft(self, fs):
        return 2 * int(round(self.win * fs / 2))

    def hop_samples(self, fs):
        return int(round(self.hop * fs))

    @property
    def n_frames_pad(self):
        return int(np.ceil(round((self.max_dur + self.pre + self.post) / self.hop, 6))) + 1

    def scale(self, hq):
        """Frequency scale actually used for audio from audio_hq (``hq``) or the Intan mic."""
        if self.freq_scale == 'auto':
            return 'linear' if hq else 'mel'
        return self.freq_scale

    def freqs(self, fs, hq):
        """Centre frequency (Hz) of each spectrogram row."""
        import librosa
        if self.scale(hq) == 'mel':
            return librosa.mel_frequencies(self.n_mels, fmin=self.fmin, fmax=self.fmax)
        f = np.arange(self.n_fft(fs) // 2 + 1) * fs / self.n_fft(fs)
        return f[(f >= self.fmin) & (f <= self.fmax)]


_MEL_CACHE = {}


def mel_spectrogram(x, p, fs, scale='mel'):
    """Log power (dB) of a mono signal sampled at ``fs``, shape (n_freq, n_frames).

    ``scale`` 'mel': ``p.n_mels`` mel bands; 'linear': the FFT bins between fmin and fmax.
    """
    import librosa
    n_fft, hop = p.n_fft(fs), p.hop_samples(fs)
    x = x - x.mean() if len(x) else x
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop, center=True)) ** 2
    if scale == 'linear':
        f = np.arange(n_fft // 2 + 1) * fs / n_fft
        S = S[(f >= p.fmin) & (f <= p.fmax)]
    else:
        key = (fs, n_fft, p.n_mels, p.fmin, p.fmax)
        if key not in _MEL_CACHE:
            _MEL_CACHE[key] = librosa.filters.mel(sr=fs, n_fft=n_fft, n_mels=p.n_mels, fmin=p.fmin, fmax=p.fmax)
        S = _MEL_CACHE[key] @ S
    # tiny floor: audio_hq is in volts (small powers) and is exactly zero between song files
    return 10 * np.log10(S + 1e-20)


def normalize_db(S_db, dyn_range):
    """Scale to 0..1 relative to the syllable's own peak (0 = dyn_range dB below peak)."""
    return np.clip((S_db - S_db.max() + dyn_range) / dyn_range, 0, 1)


def syllable_spectrogram(audio, start, stop, site_name, p, mode='pad'):
    """Normalized spectrogram of one segment.

    ``pad``: onset-aligned, zero-padded to ``max_dur`` (duration is part of the shape).
    ``stretch``: resampled in time to ``n_frames_stretch`` frames (duration removed; add it
    back as a separate feature).
    """
    x = audio.read(site_name, start - p.pre, stop + p.post)
    scale = p.scale(audio.uses_hq(site_name))
    S = normalize_db(mel_spectrogram(x, p, audio.fs(site_name), scale), p.dyn_range)
    if mode == 'pad':
        n = p.n_frames_pad
        out = np.zeros((S.shape[0], n), np.float32)
        m = min(n, S.shape[1])
        out[:, :m] = S[:, :m]
        return out
    if mode == 'stretch':
        src = np.linspace(0, 1, S.shape[1])
        dst = np.linspace(0, 1, p.n_frames_stretch)
        return np.stack([np.interp(dst, src, row) for row in S]).astype(np.float32)
    raise ValueError(mode)


def compute_specs(segs, audio, p, mode='pad', progress=True):
    it = segs.itertuples()
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(it, total=len(segs), desc='spectrograms')
        except ImportError:
            pass
    return np.stack([syllable_spectrogram(audio, r.start, r.stop, r.site, p, mode) for r in it])


def feedback_delivered(ttl, min_n=5):
    """True if the recording has at least ``min_n`` Feedback TTLs (a feedback day)."""
    return int((ttl.name == 'Feedback').sum()) >= min_n


def use_feedback(setting, ttl):
    """Resolve a notebook ``FEEDBACK`` setting: 'auto' -> feedback_delivered(ttl), else bool(setting)."""
    return feedback_delivered(ttl) if setting == 'auto' else bool(setting)


def flag_feedback(segs, ttl_by_site, fb_dur=0.06):
    """Add ``fb_onset_rel`` (s from syllable onset; NaN if no feedback overlaps) and ``match``.

    A syllable is contaminated if a Feedback TTL starts within [start - fb_dur, stop].
    """
    segs = segs.copy()
    segs['fb_onset_rel'] = np.nan
    segs['match'] = False
    for site, idx in segs.groupby('site').groups.items():
        ttl = ttl_by_site[site]
        fb = ttl.time[ttl.name == 'Feedback'].values
        mt = ttl.time[ttl.name == 'Match'].values
        s, e = segs.loc[idx, 'start'].values, segs.loc[idx, 'stop'].values
        rel = np.full(len(idx), np.nan)
        for k, (a, b) in enumerate(zip(s, e)):
            hit = fb[(fb >= a - fb_dur) & (fb <= b)]
            if len(hit):
                rel[k] = hit[0] - a
        segs.loc[idx, 'fb_onset_rel'] = rel
        j = np.searchsorted(mt, s)
        segs.loc[idx, 'match'] = (j < len(mt)) & (mt[np.minimum(j, len(mt) - 1)] <= e)
    segs['feedback'] = segs.fb_onset_rel.notna()
    return segs


# ---------------------------------------------------------------------------
# Embedding / clustering / labels
# ---------------------------------------------------------------------------

def embed(X, n_pca=50, n_neighbors=30, min_dist=0.0, metric='euclidean', random_state=0, fit_mask=None):
    """PCA -> UMAP 2D. Fit on ``fit_mask`` rows (all if None), transform the rest."""
    import umap
    from sklearn.decomposition import PCA
    X = X.reshape(len(X), -1)
    fit_mask = np.ones(len(X), bool) if fit_mask is None else np.asarray(fit_mask)
    pca = PCA(n_components=min(n_pca, X.shape[1]), random_state=random_state).fit(X[fit_mask])
    Z = pca.transform(X)
    um = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric=metric, random_state=random_state)
    emb = np.zeros((len(X), 2), np.float32)
    emb[fit_mask] = um.fit_transform(Z[fit_mask])
    if (~fit_mask).any():
        emb[~fit_mask] = um.transform(Z[~fit_mask])
    return emb, Z, pca, um


def hdbscan_cluster(emb, min_cluster_size=50, min_samples=10, epsilon=0.5):
    """HDBSCAN on the 2D embedding. ``epsilon`` (UMAP units) stops HDBSCAN from splitting a tight
    UMAP island into many sub-clusters; lower it to split more."""
    from sklearn.cluster import HDBSCAN
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                   cluster_selection_epsilon=epsilon).fit_predict(emb)


def cluster_means(specs, labels, mask=None):
    mask = np.ones(len(labels), bool) if mask is None else mask
    ids = sorted(c for c in np.unique(labels[mask]) if c != -1)
    return ids, np.stack([specs[mask & (labels == c)].mean(0) for c in ids])


def _masked_corr(a, B, n_frames):
    """Correlation of a[:, :n] with each B[k][:, :n]."""
    a = a[:, :n_frames].ravel()
    B = B[:, :, :n_frames].reshape(len(B), -1)
    a = a - a.mean()
    B = B - B.mean(1, keepdims=True)
    return (B @ a) / (np.linalg.norm(B, axis=1) * np.linalg.norm(a) + 1e-12)


def assign_by_template(specs, labels, todo, fit_mask, p, fb_onset_rel=None, dur=None, mode='pad', min_frames=3):
    """Label ``todo`` syllables by correlation with clean cluster means.

    For feedback-contaminated syllables only frames before the feedback onset are compared
    (``dur`` is needed in 'stretch' mode to find that frame); with fewer than ``min_frames`` clean
    frames (e.g. a segment that is just the feedback sound) the syllable is left unlabelled (-1).
    Returns (labels, score) where score is the best correlation (NaN for untouched rows).
    """
    labels = labels.copy()
    score = np.full(len(labels), np.nan)
    ids, means = cluster_means(specs, labels, fit_mask)
    for i in np.flatnonzero(todo):
        n = specs.shape[2]
        if fb_onset_rel is not None and np.isfinite(fb_onset_rel[i]):
            if mode == 'pad':
                n = int(np.floor((fb_onset_rel[i] + p.pre) / p.hop))
            else:
                n = int(np.floor(fb_onset_rel[i] / dur[i] * specs.shape[2]))
            if n < min_frames:
                labels[i] = -1
                continue
            n = min(n, specs.shape[2])
        r = _masked_corr(specs[i], means, n)
        labels[i] = ids[int(np.argmax(r))]
        score[i] = r.max()
    return labels, score


def similarity_matrix(specs, labels, mask=None):
    """Correlation between cluster mean spectrograms."""
    ids, means = cluster_means(specs, labels, mask)
    M = means.reshape(len(ids), -1)
    return ids, np.corrcoef(M)


def suggest_merges(ids, C, thresh=0.85):
    pairs = [(ids[i], ids[j], C[i, j]) for i in range(len(ids)) for j in range(i + 1, len(ids)) if C[i, j] >= thresh]
    return pd.DataFrame(pairs, columns=['a', 'b', 'corr']).sort_values('corr', ascending=False).reset_index(drop=True)


def apply_merges(labels, merges, drop=()):
    """``merges``: list of groups of cluster ids to merge into one; ``drop``: ids set to -1."""
    out = np.asarray(labels).copy()
    for grp in merges:
        grp = list(grp)
        out[np.isin(out, grp)] = grp[0]
    out[np.isin(out, list(drop))] = -1
    return out


def letters_by_frequency(labels, noise='x'):
    """Map cluster ids -> 'a', 'b', ... ordered by count (-1 -> ``noise``)."""
    cnt = Counter(l for l in labels if l != -1)
    alphabet = 'abcdefghijklmnopqrstuvwyz'  # 'x' reserved for unlabelled
    names = {c: alphabet[k] if k < len(alphabet) else 'C%d' % c for k, (c, _) in enumerate(cnt.most_common())}
    names[-1] = noise
    return names


# ---------------------------------------------------------------------------
# Sequences
# ---------------------------------------------------------------------------

def add_bouts(segs, max_gap=0.3):
    """``bout`` id per syllable (gap to previous syllable > max_gap starts a new bout), per site."""
    segs = segs.sort_values(['site', 'start']).reset_index(drop=True)
    gap = segs.start.values[1:] - segs.stop.values[:-1]
    new = np.r_[True, (gap > max_gap) | (segs.site.values[1:] != segs.site.values[:-1])]
    segs['gap_before'] = np.r_[np.nan, gap]
    segs.loc[new, 'gap_before'] = np.nan
    segs['bout'] = np.cumsum(new) - 1
    segs['pos_in_bout'] = segs.groupby('bout').cumcount()
    return segs


def split_fused_targets(segs, target, nxt=None, max_gap=0.1, q=0.99):
    """Split feedback-contaminated target segments that swallowed the next syllable.

    The feedback sound can fill the gap between the target and the next syllable, so the hand
    segmentation joins them. A feedback-contaminated ``target`` longer than the ``q`` quantile of
    clean target durations (and long enough to contain the next onset) is cut back to the median
    clean target duration, and a row for ``nxt`` (default: the most common clean successor) is
    inserted at the median clean target->next onset lag with the median clean ``nxt`` duration.

    Inserted rows have ``inferred=True`` and ``seg_id=-1``; split targets have ``fused=True``.
    Returns (segs, info dict).
    """
    s = segs.sort_values(['site', 'start']).reset_index(drop=True)
    lab = s.label.values
    nl = s.label.shift(-1)
    pair = (lab == target) & (s.site.shift(-1) == s.site) & ((s.start.shift(-1) - s.stop) < max_gap)
    clean = ~s.feedback.astype(bool)
    if nxt is None:
        nxt = nl[pair & clean].value_counts().idxmax()
    cp = pair & clean & (nl == nxt)
    lag = float(np.median(s.start.shift(-1)[cp] - s.start[cp]))
    t_dur = s.dur[(lab == target) & clean]
    thr = float(t_dur.quantile(q))
    n_dur = float(np.median(s.dur[(lab == nxt) & clean]))
    fused = (lab == target) & ~clean & (s.dur > thr) & (s.dur >= lag + 0.5 * n_dur)
    new = s[fused].copy()
    new['start'] = s.start[fused] + lag
    new['stop'] = np.minimum(new.start + n_dur, s.stop[fused])
    new['label'] = nxt
    new['seg_id'] = -1
    new['match'] = False
    new['fb_onset_rel'] = s.fb_onset_rel[fused] - lag
    if 'cluster' in new:
        new['cluster'] = -2
    new['inferred'] = True
    s['inferred'] = False
    s['fused'] = fused
    new['fused'] = False
    s.loc[fused, 'orig_stop'] = s.stop[fused]
    s.loc[fused, 'stop'] = s.start[fused] + min(float(t_dur.median()), lag)
    out = pd.concat([s, new]).sort_values(['site', 'start']).reset_index(drop=True)
    out['dur'] = out.stop - out.start
    return out, dict(target=target, next=nxt, lag=lag, thr=thr, next_dur=n_dur, n_fused=int(fused.sum()),
                     n_feedback_targets=int(((lab == target) & ~clean).sum()))


def bout_strings(segs, col='label'):
    return segs.groupby('bout')[col].apply(lambda s: ''.join(s)).rename('seq')


def transition_counts(segs, col='label', start='^', end='$'):
    rows = []
    for _, s in segs.groupby('bout')[col]:
        seq = [start] + list(s) + [end]
        rows += list(zip(seq[:-1], seq[1:]))
    ct = pd.crosstab(pd.Series([a for a, _ in rows], name='from'), pd.Series([b for _, b in rows], name='to'))
    order = [start] + sorted(set(segs[col])) + [end]
    return ct.reindex(index=[o for o in order if o != end], columns=[o for o in order if o != start], fill_value=0)


def ngram_counts(seqs, n_range=(2, 8), min_count=5, exclude='x'):
    rows = []
    for n in range(n_range[0], n_range[1] + 1):
        c = Counter(s[i:i + n] for s in seqs for i in range(len(s) - n + 1))
        rows += [(g, n, k) for g, k in c.items() if k >= min_count and not (exclude and exclude in g)]
    df = pd.DataFrame(rows, columns=['ngram', 'n', 'count'])
    n_bouts = len(seqs)
    df['bouts_with'] = df.ngram.map(lambda g: sum(g in s for s in seqs))
    df['frac_bouts'] = df.bouts_with / n_bouts
    return df.sort_values(['n', 'count'], ascending=[False, False]).reset_index(drop=True)


def find_motif(segs, motif, col='label'):
    """Non-overlapping occurrences of ``motif`` (literal string, or regex) inside each bout.

    One row per instance with the matched syllables' onsets/offsets and the segment row indices.
    """
    pat = re.compile(motif if any(ch in motif for ch in '[]()+*?{}|.') else re.escape(motif))
    rows = []
    for bout, g in segs.groupby('bout'):
        s = ''.join(g[col])
        for m in pat.finditer(s):
            sub = g.iloc[m.start():m.end()]
            rows.append(dict(site=sub.site.iloc[0], bout=bout, seq=m.group(), bout_seq=s, pos=m.start(),
                             t_on=sub.start.iloc[0], t_off=sub.stop.iloc[-1],
                             inferred=bool(sub.inferred.any()) if 'inferred' in sub else False,
                             onsets=sub.start.values, offsets=sub.stop.values, rows=sub.index.values))
    df = pd.DataFrame(rows)
    if len(df):
        df['dur'] = df.t_off - df.t_on
    return df


def annotate_instances(inst, ttl_by_site, stim_by_site, motif, target_label=None, fb_window=(-0.05, 0.0),
                       stim_pad=1.0):
    """Add feedback / match / stim columns to motif instances.

    - ``fb_time``/``match_time``: first Feedback / Match TTL inside [t_on + fb_window[0], t_off + fb_window[1]].
    - ``condition``: 'feedback', 'catch' (Match without Feedback) or 'none'.
    - ``target_idx``: syllable index in the motif used to align feedback analyses; the syllable that
      contains the Match (or the first ``target_label`` in the motif when there was no Match).
    - ``in_stim``: instance within ``stim_pad`` s of a stimulation bout.
    """
    inst = inst.copy()
    fbt, mtt, tidx, stim = [], [], [], []
    for r in inst.itertuples():
        default_idx = r.seq.find(target_label) if target_label else -1
        ttl = ttl_by_site[r.site]
        a, b = r.t_on + fb_window[0], r.t_off + fb_window[1]
        fb = ttl.time[(ttl.name == 'Feedback') & (ttl.time >= a) & (ttl.time <= b)].values
        mt = ttl.time[(ttl.name == 'Match') & (ttl.time >= a) & (ttl.time <= b)].values
        fbt.append(fb[0] if len(fb) else np.nan)
        mtt.append(mt[0] if len(mt) else np.nan)
        k = default_idx
        if len(mt):
            hit = np.flatnonzero((r.onsets <= mt[0]) & (r.offsets + 0.01 >= mt[0]))
            k = int(hit[0]) if len(hit) else k
        tidx.append(k)
        sb = stim_by_site.get(r.site)
        stim.append(bool(sb is not None and len(sb) and
                         in_intervals([r.t_on, r.t_off], sb.start, sb.stop, stim_pad, stim_pad).any()))
    inst['fb_time'], inst['match_time'], inst['target_idx'], inst['in_stim'] = fbt, mtt, tidx, stim
    inst['condition'] = np.where(inst.fb_time.notna(), 'feedback', np.where(inst.match_time.notna(), 'catch', 'none'))
    inst['target_on'] = [r.onsets[r.target_idx] if 0 <= r.target_idx < len(r.onsets) else np.nan
                         for r in inst.itertuples()]
    return inst


# ---------------------------------------------------------------------------
# Time warping and spike-train statistics
# ---------------------------------------------------------------------------

def anchors(inst):
    """(n_trials, 2*n_syll) onset/offset times relative to motif onset."""
    return np.stack([np.ravel(np.column_stack([r.onsets, r.offsets])) - r.t_on for r in inst.itertuples()])


def warp_times(t, a, template):
    """Piecewise-linear map of times ``t`` (relative to motif onset) from anchors ``a`` to ``template``.

    Outside the first/last anchor times are shifted (slope 1), not scaled.
    """
    t = np.asarray(t, float)
    out = np.interp(t, a, template)
    lo, hi = t < a[0], t > a[-1]
    out[lo] = t[lo] - a[0] + template[0]
    out[hi] = t[hi] - a[-1] + template[-1]
    return out


def aligned_spikes(spikes, align, window, inst=None, template=None):
    """List of spike-time arrays relative to ``align`` (per trial) within ``window``.

    With ``inst`` and ``template`` the spikes are time-warped to the template anchors (``align``
    must then be the motif onset t_on).
    """
    out = []
    for k, t0 in enumerate(align):
        i0, i1 = np.searchsorted(spikes, [t0 + window[0] - 1, t0 + window[1] + 1])
        rel = spikes[i0:i1] - t0
        if template is not None:
            r = inst.iloc[k]
            a = np.ravel(np.column_stack([r.onsets, r.offsets])) - r.t_on
            rel = warp_times(rel, a, template)
        out.append(rel[(rel >= window[0]) & (rel < window[1])])
    return out


def bin_trials(trials, window, bin_size=0.005):
    edges = np.arange(window[0], window[1] + bin_size / 2, bin_size)
    return np.stack([np.histogram(t, edges)[0] for t in trials]).astype(float), edges


def smooth(B, sigma_bins=2.0):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(B, sigma_bins, axis=-1, mode='nearest') if sigma_bins > 0 else B


def mean_pairwise_corr(R):
    """Mean Pearson correlation over all trial pairs, O(n_trials * n_bins)."""
    R = R - R.mean(1, keepdims=True)
    nrm = np.linalg.norm(R, axis=1)
    ok = nrm > 0
    Z = R[ok] / nrm[ok, None]
    n = len(Z)
    if n < 2:
        return np.nan
    s = Z.sum(0)
    return (s @ s - n) / (n * (n - 1))


def split_half_corr(R):
    """Correlation between the mean of odd and the mean of even trials."""
    a, b = R[0::2].mean(0), R[1::2].mean(0)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def reliability_test(B, sigma_bins=2.0, n_shuffle=500, rng=None, metric='split_half'):
    """Trial-to-trial reliability of a binned (trials x bins) response vs circular-shift null.

    ``metric``: 'split_half' (odd- vs even-trial PSTH correlation; sensitive for sparse units) or
    'pairwise' (mean single-trial pairwise correlation; low for sparse units even when locked).
    Returns (r, p, null_mean).
    """
    from scipy.ndimage import gaussian_filter1d
    rng = np.random.default_rng(rng)
    mean_pairwise = split_half_corr if metric == 'split_half' else mean_pairwise_corr
    # circular smoothing commutes with circular shifts, so smooth once and shift the result
    S = gaussian_filter1d(B, sigma_bins, axis=-1, mode='wrap') if sigma_bins > 0 else B
    r = mean_pairwise(S)
    if not np.isfinite(r):
        return r, 1.0, np.nan
    n, m = S.shape
    null = np.empty(n_shuffle)
    cols, rows = np.arange(m), np.arange(n)[:, None]
    for k in range(n_shuffle):
        sh = rng.integers(0, m, n)
        null[k] = mean_pairwise(S[rows, (cols[None] + sh[:, None]) % m])
    return r, (1 + np.sum(null >= r)) / (1 + n_shuffle), np.nanmean(null)


def silent_baseline_rate(spikes, segs_site, t_max, stim=None, min_gap=1.0, stim_pad=2.0):
    """Firing rate in periods at least ``min_gap`` s away from any syllable and stimulation bout."""
    s = np.sort(np.r_[segs_site.start.values])
    e = np.sort(np.r_[segs_site.stop.values])
    busy_s, busy_e = s - min_gap, e + min_gap
    if stim is not None and len(stim):
        busy_s = np.r_[busy_s, stim.start.values - stim_pad]
        busy_e = np.r_[busy_e, stim.stop.values + stim_pad]
    order = np.argsort(busy_s)
    busy_s, busy_e = busy_s[order], busy_e[order]
    # union of busy intervals, complement within [0, t_max]
    free, cur = [], 0.0
    for a, b in zip(busy_s, busy_e):
        if a > cur:
            free.append((cur, a))
        cur = max(cur, b)
    if cur < t_max:
        free.append((cur, t_max))
    if not free:
        return np.nan, 0.0
    a, b = np.array(free).T
    T = (b - a).sum()
    n = (np.searchsorted(spikes, b) - np.searchsorted(spikes, a)).sum()
    return n / T if T > 0 else np.nan, T


def bh_fdr(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    o = np.argsort(pv)
    r = pv[o] * len(pv) / (np.arange(len(pv)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty_like(pv)
    out[o] = np.minimum(r, 1)
    q[ok] = out
    return q


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_spec(ax, S, p, t0=0.0, cmap='magma', **kw):
    """Show a normalized spectrogram; x in seconds from ``t0``, y in mel bins (Hz labelled)."""
    n = S.shape[1]
    ext = (t0 - p.pre, t0 - p.pre + n * p.hop, 0, S.shape[0])
    ax.imshow(S, origin='lower', aspect='auto', cmap=cmap, extent=ext, vmin=0, vmax=1, **kw)
    ax.set_yticks([])
    return ax


def plot_audio_spec(ax, audio, site, t0, t1, p, channel=MIC_CHANNEL, cmap='magma', t_ref=0.0):
    """Spectrogram of a stretch of raw audio; x axis is time minus ``t_ref``."""
    x = audio.read(site, t0, t1, channel)
    S = mel_spectrogram(x, p, audio.fs(site, channel), p.scale(audio.uses_hq(site, channel)))
    vmax = np.percentile(S, 99.5)
    a = t0 - t_ref
    ax.imshow(S, origin='lower', aspect='auto', cmap=cmap, extent=(a, a + S.shape[1] * p.hop, 0, S.shape[0]),
              vmin=vmax - p.dyn_range + 5, vmax=vmax)
    ax.set_yticks([])
    return ax


def label_colors(labels):
    import matplotlib.pyplot as plt
    uniq = [l for l in sorted(set(labels)) if l not in (-1, 'x')]
    cmap = plt.get_cmap('tab20' if len(uniq) > 10 else 'tab10')
    col = {l: cmap(k % cmap.N) for k, l in enumerate(uniq)}
    col[-1] = col['x'] = (0.6, 0.6, 0.6, 1.0)
    return col


def raster(ax, trials, color='k', y0=0, ms=1.5, colors=None):
    for k, t in enumerate(trials):
        ax.plot(t, np.full(len(t), y0 + k), '|', color=colors[k] if colors is not None else color, ms=ms, mew=0.6)
    ax.set_ylim(y0 - 0.5, y0 + len(trials) - 0.5)
    return ax


def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


def load_json(path):
    with open(path) as f:
        return json.load(f)
