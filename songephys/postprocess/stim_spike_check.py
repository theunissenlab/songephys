"""How far can the spikes right after a stimulation pulse be trusted?

The binary is zeroed around every delivered pulse (about -0.5 to +2 ms, see
``preprocess.ephys.stim_artifact``), and what follows the blank can still carry
some residual artefact. A spike that Kilosort places within a few ms of a pulse
was therefore matched on a partly zeroed, possibly contaminated waveform. This
module answers two questions after sorting:

1. **Which detected spikes are doubtful?** (``score_stim_spikes``)
   Every spike within ``window_ms`` of a pulse is re-read from the binary and
   compared with its cluster's mean waveform, built only from spikes far from any
   pulse. Everything is in noise units (each channel divided by its noise SD) and
   uses only the samples outside the blank:

   - ``frac_valid``  share of the template's energy that lies outside the blank;
   - ``amp``         least-squares scale of the template (1 = a typical spike);
   - ``resid``       RMS of what is left after subtracting the scaled template;
   - ``margin``      variance explained by the own template minus the best
                     neighbouring cluster's (negative: a neighbour fits better);
   - ``far_rms``     RMS on channels far from the unit (a real spike is local,
                     residual artefact is not).

   ``amp``, ``resid`` and ``margin`` are turned into percentiles (``p_amp``,
   ``p_resid``, ``p_margin``) against the cluster's own baseline spikes scored
   *with the same samples blanked*, so a unit that always fits loosely, or always
   resembles a neighbour, is not penalised. ``verdict`` is one of
   ``ok / unscorable / other_unit / artifact / bad_fit / ambiguous``; for
   ``other_unit`` (a clean spike of a neighbouring cluster) ``best_other`` names
   the cluster it fits.

2. **Which spikes could not have been detected?** (``detection_curve``)
   The cluster's mean waveform is added to real data at a range of latencies
   after real pulses, the blank is re-applied, and Kilosort's detection statistic
   (projection of the whitened data on the cluster's template, threshold
   ``Th_learned``) is evaluated with and without the added spike. This gives, per
   cluster and latency, the chance a spike would be detected and the chance the
   residual artefact alone crosses threshold. It emulates Kilosort's matching
   step only (no drift correction, no competition between templates), so it also
   reports the same number for quiet data (``detect_base``) as a reference.

3. **Which cluster does each post-stim spike really belong to?** (``run_stim_reassign``)
   Ignoring Kilosort's label, every spike in the window is fitted to all nearby
   clusters and given to the one it fits, or to a "bad" cluster if it fits none
   (artefact, or two spikes on top of each other). Written to separate files; the
   sort itself is not changed.

Usage::

    from songephys.postprocess import stim_spike_check as ssc
    out = ssc.run_stim_spike_check('sites/<site>/ks4_xxx')     # writes CSVs into ks_dir
    out['spikes'], out['units'], out['curve']
    fix = ssc.run_stim_reassign('sites/<site>/ks4_xxx')        # writes spike_clusters_stimfix.npy
"""
import os

import numpy as np
import pandas as pd

VERDICTS = ('ok', 'unscorable', 'other_unit', 'artifact', 'bad_fit', 'ambiguous')


# ---------------------------------------------------------------------------
# Pure numpy scoring (tested without any files)
# ---------------------------------------------------------------------------

def shifted_bank(templates, max_shift):
    """(K, T, C) templates -> (K, S, T, C) copies shifted by -max_shift..max_shift samples (zero padded)."""
    K, T, C = templates.shape
    shifts = np.arange(-max_shift, max_shift + 1)
    out = np.zeros((K, len(shifts), T, C), templates.dtype)
    for i, s in enumerate(shifts):
        if s == 0:
            out[:, i] = templates
        elif s > 0:
            out[:, i, s:] = templates[:, :-s]
        else:
            out[:, i, :s] = templates[:, -s:]
    return out


def masked_scores(X, own, others=None, valid=None, amp_range=(0.7, 1.4), max_shift=2):
    """Score snippets against a template using only the valid samples.

    X      : (N, T, C) snippets in noise units
    own    : (T, C) the cluster's mean waveform
    others : (K, T, C) neighbouring clusters' mean waveforms on the same channels, or None
    valid  : (T,) bool, False for blanked samples (None = all valid)
    When comparing clusters each template may only be scaled within ``amp_range``,
    so two units with the same shape but different sizes can be told apart.
    Returns dict of (N,) arrays: amp, corr, resid, ev_own, ev_other, margin, best_other
    (index into ``others``, -1 if none), resid_other (RMS left after subtracting the
    best neighbour), plus scalar frac_valid.
    """
    X = np.asarray(X, np.float64)
    T, C = own.shape
    valid = np.ones(T, bool) if valid is None else np.asarray(valid, bool)
    Xv = X[:, valid].reshape(len(X), -1)
    n = max(Xv.shape[1], 1)
    xx = (Xv ** 2).sum(1)
    e_all = float((own ** 2).sum())
    frac_valid = float((own[valid] ** 2).sum() / e_all) if e_all > 0 else 0.0

    def explained(bank):                     # bank (M, T, C) -> ev (N, M)
        B = bank[:, valid].reshape(len(bank), -1).astype(np.float64)
        nb = (B ** 2).sum(1)
        dot = Xv @ B.T
        a = np.clip(dot / np.maximum(nb, 1e-12), *amp_range)
        r2 = xx[:, None] - 2 * a * dot + a ** 2 * nb
        return 1 - r2 / np.maximum(xx[:, None], 1e-12)

    w = own[valid].ravel().astype(np.float64)
    ww = max(float(w @ w), 1e-12)
    dot = Xv @ w
    amp = dot / ww
    corr = dot / np.sqrt(np.maximum(xx, 1e-12) * ww)
    resid = np.sqrt(np.maximum(xx - 2 * amp * dot + amp ** 2 * ww, 0) / n)
    ev_own = explained(shifted_bank(own[None], max_shift)[0]).max(1)
    if others is not None and len(others):
        K = len(others)
        ev = explained(shifted_bank(np.asarray(others), max_shift).reshape(-1, T, C)).reshape(len(X), K, -1).max(2)
        best = ev.argmax(1)
        ev_other = ev[np.arange(len(X)), best]
        resid_other = np.sqrt(np.maximum(1 - ev_other, 0) * xx / n)
    else:
        best = np.full(len(X), -1)
        ev_other = np.zeros(len(X))
        resid_other = np.full(len(X), np.inf)
    return dict(amp=amp, corr=corr, resid=resid, ev_own=ev_own, ev_other=ev_other,
                margin=ev_own - ev_other, best_other=best, resid_other=resid_other, frac_valid=frac_valid)


def percentile_vs(base, x, side='low'):
    """Fraction of baseline values at least as extreme as x.

    side='high': P(base >= x) (small when x is unusually large);
    side='low' : P(base <= x); side='two': 2 * min of the two, capped at 1.
    """
    base = np.sort(np.asarray(base, float))
    x = np.asarray(x, float)
    n = max(len(base), 1)
    le = np.searchsorted(base, x, side='right') / n
    ge = 1 - np.searchsorted(base, x, side='left') / n
    if side == 'high':
        return ge
    if side == 'low':
        return le
    return np.minimum(1.0, 2 * np.minimum(le, ge))


def classify(frac_valid, p_resid, p_amp, margin, p_margin, far_rms, far_hi, resid_other=np.inf, resid_hi=0.0,
             min_valid=0.3, p_bad=0.01, p_ambig=0.05):
    """Verdict per spike (arrays broadcast).

    Order of precedence: unscorable (too little waveform outside the blank),
    other_unit (bad fit to its own cluster, but a neighbour fits better and leaves
    no more residual than this cluster's own baseline spikes do: ``resid_other <=
    resid_hi``), artifact, bad_fit, ambiguous, ok.
    """
    frac_valid, p_resid, p_amp, margin, p_margin, far_rms, resid_other, resid_hi = np.broadcast_arrays(
        frac_valid, p_resid, p_amp, margin, p_margin, far_rms, resid_other, resid_hi)
    v = np.full(frac_valid.shape, 'ok', dtype=object)
    v[(margin < 0) & (p_margin < p_ambig)] = 'ambiguous'
    bad = (p_resid < p_bad) | (p_amp < p_bad)
    v[bad] = 'bad_fit'
    v[bad & (far_rms > far_hi)] = 'artifact'
    v[bad & (margin < 0) & (resid_other <= resid_hi)] = 'other_unit'
    v[frac_valid < min_valid] = 'unscorable'
    return v


def ks_stat(xw, template):
    """Kilosort's matching statistic for whitened snippets xw (..., T, C): <x, w> / |w| (detected if > Th)."""
    return (xw * template).sum((-2, -1)) / max(float(np.sqrt((template ** 2).sum())), 1e-12)


# ---------------------------------------------------------------------------
# Reading a sort
# ---------------------------------------------------------------------------

class Sort:
    """A Kilosort/phy folder plus its binary, with the stim pulses from events.csv."""

    def __init__(self, ks_dir, by='clusters', bin_path=None):
        self.ks_dir = ks_dir
        load = lambda f: np.load(os.path.join(ks_dir, f))
        ns = {}
        with open(os.path.join(ks_dir, 'params.py')) as f:
            exec(f.read(), {}, ns)
        self.fs = float(ns['sample_rate'])
        self.n_chan = int(ns['n_channels_dat'])
        path = bin_path or ns['dat_path']
        path = path[0] if isinstance(path, (list, tuple)) else path
        if not os.path.isabs(path):
            path = os.path.join(ks_dir, path)
        self.data = np.memmap(path, dtype=ns.get('dtype', 'int16'), mode='r').reshape(-1, self.n_chan)
        self.n_samples = len(self.data)
        self.st = load('spike_times.npy').ravel().astype(np.int64)
        self.tmpl = load('spike_templates.npy').ravel()
        self.clu = load('spike_clusters.npy').ravel() if by == 'clusters' else self.tmpl
        self.templates = np.load(os.path.join(ks_dir, 'templates.npy'), mmap_mode='r')
        self.nt = self.templates.shape[1]
        self.pos = load('channel_positions.npy').astype(float)
        self.wrot = load('whitening_mat.npy').astype(np.float64)
        self.n0, self.th = 20, 8.0
        ops_path = os.path.join(ks_dir, 'ops.npy')
        if os.path.exists(ops_path):
            ops = np.load(ops_path, allow_pickle=True).item()
            self.n0 = int(ops.get('nt0min', self.n0))
            self.th = float(ops.get('Th_learned', self.th))
        ev = pd.read_csv(os.path.join(ks_dir, 'events.csv'))
        ev = ev[(ev.event == 'stim') & (ev.delivered.astype(str).str.lower() == 'true')]
        self.onsets = ev['sample'].values.astype(np.int64)
        self.bout = ev['bout'].values if 'bout' in ev else np.zeros(len(ev))
        self.polarity = ev['polarity'].astype(str).values if 'polarity' in ev else np.full(len(ev), '')
        self.current = ev['current_ua'].values if 'current_ua' in ev else np.full(len(ev), np.nan)
        self.blank = self._find_blanks()
        self.noise = self._noise_sd()

    def snippets(self, samples, chans=None):
        """(N, nt, C) float32 snippets with the spike sample at index n0 (zeros where off the ends)."""
        chans = slice(None) if chans is None else chans
        n_c = self.n_chan if isinstance(chans, slice) else len(chans)
        out = np.zeros((len(samples), self.nt, n_c), np.float32)
        for i, s in enumerate(np.asarray(samples, np.int64)):
            a, b = s - self.n0, s - self.n0 + self.nt
            if a < 0 or b > self.n_samples:
                continue
            out[i] = self.data[a:b][:, chans]
        return out

    def _find_blanks(self, search_ms=5.0):
        """(n_pulses, 2) [start, stop) of the run of all-zero samples containing each pulse onset."""
        n = int(search_ms * self.fs / 1e3)
        out = np.zeros((len(self.onsets), 2), np.int64)
        for i, on in enumerate(self.onsets):
            a, b = max(0, on - n), min(self.n_samples, on + n)
            z = ~np.asarray(self.data[a:b]).any(1)
            k = on - a
            if not z[k]:
                out[i] = on, on
                continue
            lo = k - np.argmax(~z[:k + 1][::-1]) + 1 if (~z[:k + 1]).any() else 0
            hi = k + np.argmax(~z[k:]) if (~z[k:]).any() else len(z)
            out[i] = a + lo, a + hi
        return out

    def _noise_sd(self, n_chunks=30, chunk=15000, seed=0):
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, max(self.n_samples - chunk, 1), n_chunks)
        mad = [np.median(np.abs(np.asarray(self.data[s:s + chunk], np.float32)), 0) for s in starts]
        return np.maximum(1.4826 * np.median(mad, 0), 1e-6)

    def latency(self, samples):
        """(pulse index, samples since that pulse) for the last delivered pulse at or before each sample (-1 if none)."""
        i = np.searchsorted(self.onsets, samples, side='right') - 1
        lat = np.where(i >= 0, samples - self.onsets[np.maximum(i, 0)], np.iinfo(np.int64).max)
        return i, lat

    def far_from_stim(self, samples, before_ms=5.0, after_ms=50.0):
        """True for samples not within [-before_ms, after_ms] of any delivered pulse."""
        if not len(self.onsets):
            return np.ones(len(samples), bool)
        _, lat = self.latency(samples)
        j = np.searchsorted(self.onsets, samples, side='left')
        nxt = np.where(j < len(self.onsets), self.onsets[np.minimum(j, len(self.onsets) - 1)] - samples,
                       np.iinfo(np.int64).max)
        return (lat > after_ms * self.fs / 1e3) & (nxt > before_ms * self.fs / 1e3)

    def valid_mask(self, sample, pulse):
        """(nt,) bool: which samples of a snippet at ``sample`` lie outside pulse's blank."""
        t = sample - self.n0 + np.arange(self.nt)
        return (t < self.blank[pulse, 0]) | (t >= self.blank[pulse, 1])


def mean_waveforms(sort, n_base=300, min_spikes=30, seed=0, progress=True):
    """Mean waveform of every cluster from spikes far from any pulse.

    Returns (ids, means (K, nt, n_chan) in noise units, base (dict id -> sample times used)).
    """
    rng = np.random.default_rng(seed)
    far = sort.far_from_stim(sort.st)
    order = np.argsort(sort.clu, kind='stable')
    uniq, starts, counts = np.unique(sort.clu[order], return_index=True, return_counts=True)
    ids, means, base = [], [], {}
    for k, (cid, s0, n) in enumerate(zip(uniq, starts, counts)):
        idx = order[s0:s0 + n]
        idx = idx[far[idx]]
        if len(idx) < min_spikes:
            continue
        if len(idx) > n_base:
            idx = np.sort(rng.choice(idx, n_base, replace=False))
        s = sort.st[idx]
        ids.append(int(cid))
        means.append(sort.snippets(s).mean(0) / sort.noise)
        base[int(cid)] = s
        if progress and (k + 1) % 100 == 0:
            print('  mean waveforms: %d/%d clusters' % (k + 1, len(uniq)))
    return np.asarray(ids), np.asarray(means, np.float32), base


# ---------------------------------------------------------------------------
# 1. Confidence of the detected spikes
# ---------------------------------------------------------------------------

def score_stim_spikes(sort, wf=None, window_ms=8.0, n_local=12, n_others=5, other_dist_um=150.0,
                      far_um=300.0, max_shift=2, min_valid=0.3, p_bad=0.01, p_ambig=0.05, progress=True):
    """Score every spike within ``window_ms`` after a delivered pulse. Returns (spikes_df, units_df)."""
    ids, means, base = wf if wf is not None else mean_waveforms(sort, progress=progress)
    row_of = {int(c): i for i, c in enumerate(ids)}
    peak = np.abs(means).max(1).argmax(1)                               # peak channel per cluster
    pulse, lat = sort.latency(sort.st)
    sel = np.nonzero((pulse >= 0) & (lat >= 0) & (lat <= window_ms * sort.fs / 1e3))[0]
    rec_s = sort.n_samples / sort.fs
    spikes, units = [], []
    for cid in np.unique(sort.clu[sel]):
        idx = sel[sort.clu[sel] == cid]
        if int(cid) not in row_of:
            spikes.append(pd.DataFrame(dict(spike=idx, cluster=int(cid), verdict='unscorable')))
            continue
        r = row_of[int(cid)]
        d = np.hypot(*(sort.pos - sort.pos[peak[r]]).T)
        loc = np.sort(np.argsort(d)[:n_local])
        far = np.nonzero(d > far_um)[0]
        own = means[r][:, loc]
        # neighbours: clusters peaking nearby, most similar first
        near = np.nonzero((np.hypot(*(sort.pos[peak] - sort.pos[peak[r]]).T) <= other_dist_um)
                          & (np.arange(len(ids)) != r))[0]
        if len(near):
            cand = means[near][:, :, loc]
            sim = (cand * own).sum((1, 2)) / np.sqrt((cand ** 2).sum((1, 2)) * (own ** 2).sum() + 1e-12)
            near = near[np.argsort(-sim)[:n_others]]
        others = means[near][:, :, loc]
        Xb_all = sort.snippets(base[int(cid)]) / sort.noise
        Xb = Xb_all[:, :, loc]
        far_hi = np.percentile(np.sqrt((Xb_all[:, :, far] ** 2).mean((1, 2))), 99) if len(far) else np.inf
        Xs_all = sort.snippets(sort.st[idx]) / sort.noise
        masks = np.stack([sort.valid_mask(s, p) for s, p in zip(sort.st[idx], pulse[idx])])
        out = {k: np.full(len(idx), np.nan) for k in
               ('frac_valid', 'amp', 'corr', 'resid', 'margin', 'p_amp', 'p_resid', 'p_margin', 'far_rms',
                'resid_other', 'resid_hi')}
        best_other = np.full(len(idx), -1)
        for key in np.unique(masks, axis=0):
            m = (masks == key).all(1)
            if not key.any():
                out['frac_valid'][m] = 0.0
                continue
            s = masked_scores(Xs_all[m][:, :, loc], own, others, key, max_shift=max_shift)
            b = masked_scores(Xb, own, others, key, max_shift=max_shift)
            for k in ('amp', 'corr', 'resid', 'margin', 'resid_other'):
                out[k][m] = s[k]
            out['frac_valid'][m] = s['frac_valid']
            out['p_amp'][m] = percentile_vs(b['amp'], s['amp'], 'two')
            out['p_resid'][m] = percentile_vs(b['resid'], s['resid'], 'high')
            out['p_margin'][m] = percentile_vs(b['margin'], s['margin'], 'low')
            out['resid_hi'][m] = np.percentile(b['resid'], 99)
            if len(near):
                best_other[m] = ids[near][s['best_other']]
            if len(far):
                out['far_rms'][m] = np.sqrt((Xs_all[m][:, key][:, :, far] ** 2).mean((1, 2)))
        nan0 = lambda a: np.nan_to_num(a, nan=0.0)
        verdict = classify(nan0(out['frac_valid']), nan0(out['p_resid']), nan0(out['p_amp']),
                           nan0(out['margin']), nan0(out['p_margin']), nan0(out['far_rms']), far_hi,
                           np.nan_to_num(out['resid_other'], nan=np.inf), nan0(out['resid_hi']),
                           min_valid, p_bad, p_ambig)
        df = pd.DataFrame(dict(spike=idx, cluster=int(cid), sample=sort.st[idx], pulse=pulse[idx],
                               latency_ms=lat[idx] / sort.fs * 1e3, bout=sort.bout[pulse[idx]],
                               polarity=sort.polarity[pulse[idx]], current_ua=sort.current[pulse[idx]],
                               **out, confidence=np.minimum(nan0(out['p_resid']), nan0(out['p_amp'])),
                               best_other=best_other, verdict=verdict))
        spikes.append(df)
        n_all = int((sort.clu == cid).sum())
        expected = n_all / rec_s * window_ms / 1e3 * len(sort.onsets)
        ok = df[df.verdict == 'ok']
        units.append(dict(cluster=int(cid), peak_channel=int(peak[r]), depth_um=float(sort.pos[peak[r], 1]),
                          n_post_stim=len(df), n_expected=round(expected, 2),
                          **{'n_' + v: int((df.verdict == v).sum()) for v in VERDICTS},
                          frac_ok=float((df.verdict == 'ok').mean()),
                          ok_latency_ms=float(ok.latency_ms.median()) if len(ok) else np.nan,
                          ok_jitter_ms=float(ok.latency_ms.std()) if len(ok) > 1 else np.nan,
                          ok_pulse_frac=ok.pulse.nunique() / max(len(sort.onsets), 1)))
        if progress:
            print('  cluster %d: %d post-stim spikes, %d ok' % (cid, len(df), len(ok)))
    spikes_df = pd.concat(spikes, ignore_index=True) if spikes else pd.DataFrame()
    units_df = pd.DataFrame(units)
    if len(units_df):
        units_df = units_df.sort_values('n_ok', ascending=False).reset_index(drop=True)
    return spikes_df, units_df


# ---------------------------------------------------------------------------
# 2. Could a spike have been detected? (injection test)
# ---------------------------------------------------------------------------

def detection_curve(sort, clusters, wf, latencies_ms=None, n_pulses=200, n_quiet=200, seed=0, progress=True):
    """Chance of detecting each cluster's spike at each latency after a pulse.

    For every cluster and latency: add the mean waveform (scaled by an amplitude
    drawn from the cluster's own baseline spikes) to real data that far after real
    pulses, re-zero the blank, whiten and apply Kilosort's threshold.
    Returns a DataFrame: cluster, latency_ms, n, detect (with the added spike),
    false_pos (the data alone), detect_base and false_pos_base (the same in quiet
    data, identical for every latency), frac_valid.
    """
    rng = np.random.default_rng(seed)
    ids, means, base = wf
    row_of = {int(c): i for i, c in enumerate(ids)}
    lat_ms = np.arange(0.5, 8.01, 0.25) if latencies_ms is None else np.asarray(latencies_ms, float)
    lat_n = np.round(lat_ms * sort.fs / 1e3).astype(int)
    pulses = np.arange(len(sort.onsets))
    if len(pulses) > n_pulses:
        pulses = np.sort(rng.choice(pulses, n_pulses, replace=False))
    span = lat_n.max() + sort.nt
    blocks = np.stack([np.asarray(sort.data[on - sort.n0:on - sort.n0 + span], np.float32)
                       for on in sort.onsets[pulses]])                    # (P, span, C), raw units
    rel = np.arange(span) - sort.n0                                       # sample relative to the pulse
    blanked = ((rel[None, :] + sort.onsets[pulses][:, None] >= sort.blank[pulses, 0][:, None])
               & (rel[None, :] + sort.onsets[pulses][:, None] < sort.blank[pulses, 1][:, None]))
    quiet_t = np.sort(rng.integers(sort.nt, sort.n_samples - sort.nt, 4 * n_quiet))
    quiet_t = quiet_t[sort.far_from_stim(quiet_t)][:n_quiet]
    quiet = sort.snippets(quiet_t)
    rows = []
    for cid in clusters:
        if int(cid) not in row_of:
            continue
        w_raw = means[row_of[int(cid)]] * sort.noise                      # (nt, C) raw units
        tid = np.bincount(sort.tmpl[sort.clu == cid]).argmax()
        tmpl = np.asarray(sort.templates[tid], np.float64)
        stat = lambda x: ks_stat(x.astype(np.float64) @ sort.wrot.T, tmpl)
        # amplitudes of the cluster's own baseline spikes (least-squares scale of the mean waveform)
        Xb = sort.snippets(base[int(cid)])
        amps = (Xb * w_raw).sum((1, 2)) / max(float((w_raw ** 2).sum()), 1e-12)
        own_t = sort.st[sort.clu == cid]
        q_amp = rng.choice(amps, len(quiet))
        det_base = float((stat(quiet + q_amp[:, None, None] * w_raw) > sort.th).mean())
        fp_base = float((stat(quiet) > sort.th).mean())
        e_all = float((w_raw ** 2).sum())
        for L, L_ms in zip(lat_n, lat_ms):
            seg = blocks[:, L:L + sort.nt]                                # spike sample = onset + L
            valid = ~blanked[:, L:L + sort.nt]
            # leave out pulses where the cluster really fired within 1 ms of the injection time
            t_inj = sort.onsets[pulses] + L
            j = np.searchsorted(own_t, t_inj)
            near = np.minimum(np.abs(own_t[np.minimum(j, len(own_t) - 1)] - t_inj),
                              np.abs(own_t[np.maximum(j - 1, 0)] - t_inj)) if len(own_t) else np.full(len(t_inj), 10 ** 9)
            keep = near > sort.fs / 1e3
            if not keep.any():
                continue
            a = rng.choice(amps, int(keep.sum()))
            inj = (seg[keep] + a[:, None, None] * w_raw) * valid[keep][:, :, None]
            fv = ((w_raw ** 2)[None] * valid[keep][:, :, None]).sum((1, 2)) / max(e_all, 1e-12)
            rows.append(dict(cluster=int(cid), latency_ms=float(L_ms), n=int(keep.sum()),
                             detect=float((stat(inj) > sort.th).mean()),
                             false_pos=float((stat(seg[keep]) > sort.th).mean()),
                             detect_base=det_base, false_pos_base=fp_base, frac_valid=float(fv.mean())))
        if progress:
            print('  detection curve: cluster %d (quiet-data detection %.2f)' % (cid, det_base))
    return pd.DataFrame(rows)


def earliest_detectable(curve, frac=0.5):
    """Per cluster: first latency from which detection stays >= frac * detect_base (NaN if never)."""
    out = {}
    for cid, g in curve.groupby('cluster'):
        g = g.sort_values('latency_ms')
        ok = (g.detect >= frac * g.detect_base).values
        bad = np.nonzero(~ok)[0]
        k = bad[-1] + 1 if len(bad) else 0
        out[cid] = float(g.latency_ms.values[k]) if k < len(g) else np.nan
    return pd.Series(out, name='earliest_detect_ms')


# ---------------------------------------------------------------------------
# Run everything and write the results next to the sort
# ---------------------------------------------------------------------------

def run_stim_spike_check(ks_dir, by='clusters', window_ms=8.0, curve_min_spikes=20, curve_clusters=None,
                         write=True, progress=True, **score_kw):
    """Score post-stim spikes and run the injection test; optionally write into ``ks_dir``:

    stim_spike_check.csv (one row per spike), stim_unit_check.csv (one row per cluster),
    stim_detect_curve.csv, and cluster_stim_ok.tsv (a phy column: share of each
    cluster's post-stim spikes that pass).
    ``curve_clusters``: clusters for the injection test (default: those with at
    least ``curve_min_spikes`` passing spikes).
    """
    sort = Sort(ks_dir, by=by)
    if not len(sort.onsets):
        raise ValueError('no delivered stim pulses in %s' % os.path.join(ks_dir, 'events.csv'))
    wf = mean_waveforms(sort, progress=progress)
    spikes, units = score_stim_spikes(sort, wf, window_ms=window_ms, progress=progress, **score_kw)
    if curve_clusters is None:
        curve_clusters = units.cluster[units.n_ok >= curve_min_spikes].tolist() if len(units) else []
    curve = detection_curve(sort, curve_clusters, wf, progress=progress)
    if len(curve) and len(units):
        units = units.merge(earliest_detectable(curve).rename_axis('cluster').reset_index(), on='cluster', how='left')
    if write:
        spikes.to_csv(os.path.join(ks_dir, 'stim_spike_check.csv'), index=False)
        units.to_csv(os.path.join(ks_dir, 'stim_unit_check.csv'), index=False)
        curve.to_csv(os.path.join(ks_dir, 'stim_detect_curve.csv'), index=False)
        if by == 'clusters' and len(units):
            units[['cluster', 'frac_ok']].rename(columns={'cluster': 'cluster_id', 'frac_ok': 'stim_ok'}).round(2) \
                .to_csv(os.path.join(ks_dir, 'cluster_stim_ok.tsv'), sep='\t', index=False)
    return dict(spikes=spikes, units=units, curve=curve, sort=sort)


# ---------------------------------------------------------------------------
# 3. Reassign every post-stim spike to the cluster it fits, or to "bad"
# ---------------------------------------------------------------------------

def fit_template(X, w, valid=None, amp_range=(0.7, 1.4), max_shift=2):
    """Best fit of one template to snippets, amplitude limited to ``amp_range``, shift up to ``max_shift``.

    X (N, T, C), w (T, C), valid (T,) bool. Returns (amp, resid, gain, ev): the scale
    used, the RMS left over the valid samples, the squared signal removed, and that
    as a fraction of the snippet's squared signal (explained variance).
    """
    X = np.asarray(X, np.float64)
    T = w.shape[0]
    valid = np.ones(T, bool) if valid is None else np.asarray(valid, bool)
    Xv = X[:, valid].reshape(len(X), -1)
    n = max(Xv.shape[1], 1)
    xx = (Xv ** 2).sum(1)
    B = shifted_bank(np.asarray(w)[None], max_shift)[0][:, valid].reshape(2 * max_shift + 1, -1).astype(np.float64)
    nb = (B ** 2).sum(1)
    dot = Xv @ B.T
    a = np.clip(dot / np.maximum(nb, 1e-12), *amp_range)
    gain = 2 * a * dot - a ** 2 * nb                       # squared error removed, (N, S)
    k = gain.argmax(1)
    i = np.arange(len(X))
    return a[i, k], np.sqrt(np.maximum(xx - gain[i, k], 0) / n), gain[i, k], gain[i, k] / np.maximum(xx, 1e-12)


def local_energy(means, local):
    """Share of each mean waveform's energy that lies on its own local channels ((K,) array).

    Near 1 for a spike; low for a waveform spread over the whole probe (noise or artefact cluster).
    """
    tot = (np.asarray(means, np.float64) ** 2).sum((1, 2))
    loc = np.array([(np.asarray(m[:, ch], np.float64) ** 2).sum() for m, ch in zip(means, local)])
    return loc / np.maximum(tot, 1e-12)


def find_new_units(sort, samples, home, masks, pool, chan_d, n_local=12, region_um=100.0, amp_range=(0.7, 1.4),
                   max_shift=2, min_valid=0.3, min_n=10, min_ev=0.6, min_peak=5.0, min_top4=0.5, max_units=200):
    """Group spikes that fit no cluster into new units by waveform.

    ``pool`` (bool) marks the spikes to group; ``home`` is each spike's nearest
    channel and ``masks`` its valid samples. Working from the channel with the most
    pooled spikes: take the pooled, fully valid spikes within ``region_um``, start
    from the median waveform of those on that channel, and alternate between
    "members = spikes the template explains (explained variance >= ``min_ev``,
    amplitude within ``amp_range``)" and "template = mean of the members". A group
    of at least ``min_n`` whose template is a local spike (peak >= ``min_peak``
    noise SDs, >= ``min_top4`` of its energy on its 4 largest of the ``n_local``
    channels; residual artefact is alike on all channels) becomes a unit. Partly
    blanked pooled spikes are then tested against the finished templates.

    Returns (label (N,) int, -1 = none; fit (N, 2) amp and resid for labelled spikes).
    """
    samples = np.asarray(samples)
    label = np.full(len(samples), -1)
    fit = np.full((len(samples), 2), np.nan)
    full = masks.all(1)
    remaining = np.asarray(pool, bool) & full & (home >= 0)
    templates = []
    while remaining.any() and len(templates) < max_units:
        h = np.bincount(home[remaining], minlength=len(chan_d)).argmax()
        idx = np.nonzero(remaining & (chan_d[h][np.maximum(home, 0)] <= region_um))[0]
        seed = home[idx] == h
        ok = False
        if len(idx) >= min_n:
            ch = np.sort(np.argsort(chan_d[h])[:n_local])
            X = sort.snippets(samples[idx], ch) / sort.noise[ch]
            w = np.median(X[seed], 0)
            mem = np.zeros(len(idx), bool)
            for _ in range(5):
                a, res, _, ev = fit_template(X, w, None, amp_range, max_shift)
                mem = ev >= min_ev
                if mem.sum() < min_n:
                    break
                w = X[mem].mean(0)
            e = np.sort((w ** 2).sum(0))[::-1]
            ok = mem.sum() >= min_n and np.abs(w).max() >= min_peak and e[:4].sum() >= min_top4 * e.sum()
        if ok:
            k = len(templates)
            templates.append((h, ch, w))
            label[idx[mem]] = k
            fit[idx[mem]] = np.c_[a[mem], res[mem]]
            remaining[idx[mem]] = False
        else:
            remaining[idx[seed]] = False                   # nothing to be made of this channel's spikes
    # partly blanked spikes: do they fit one of the new templates?
    part = np.nonzero(np.asarray(pool, bool) & ~full & (home >= 0) & masks.any(1))[0]
    for k, (h, ch, w) in enumerate(templates):
        idx = part[(chan_d[h][home[part]] <= region_um) & (label[part] < 0)]
        if not len(idx):
            continue
        X = sort.snippets(samples[idx], ch) / sort.noise[ch]
        e = float((w ** 2).sum())
        for key in np.unique(masks[idx], axis=0):
            if (w[key] ** 2).sum() < min_valid * e:
                continue
            j = np.nonzero((masks[idx] == key).all(1))[0]
            a, res, _, ev = fit_template(X[j], w, key, amp_range, max_shift)
            good = ev >= min_ev
            label[idx[j[good]]] = k
            fit[idx[j[good]]] = np.c_[a[good], res[good]]
    return label, fit


def reassign_stim_spikes(sort, wf=None, window_ms=8.0, cand_dist_um=150.0, n_local=12, n_base=200,
                         amp_range=(0.7, 1.4), max_shift=2, min_valid=0.3, accept_pct=99.0,
                         accept_sd=4.0, keep_ratio=0.5, dedupe_ms=0.3, min_local_energy=0.5,
                         new_units=True, new_unit_min_n=10, new_unit_min_ev=0.6, spike_idx=None, progress=True):
    """Give every spike within ``window_ms`` after a delivered pulse to the cluster it fits best.

    ``spike_idx``: score these spikes (indices into spike_times) instead, e.g. spikes
    far from any pulse as a control for how often the procedure disagrees with
    Kilosort when there is no artefact.

    Kilosort's label is ignored. For each spike the candidates are the clusters whose
    mean waveform peaks within ``cand_dist_um`` of the spike (Kilosort's spike
    position if saved, else its cluster's peak channel). All candidates are fitted on
    the same data: the ``n_local`` channels nearest the spike, only the samples
    outside the blank, amplitude limited to ``amp_range``. The candidate that removes
    the most signal (leaves the least) is the best fit. It is accepted if what is left
    over is no larger than a limit set by that cluster's own spikes away from stim,
    fitted with the same samples blanked: the larger of their ``accept_pct``
    percentile and their median + ``accept_sd`` robust SDs (the second keeps the
    limit from being too tight for a clean unit; data shortly after a pulse is a
    little noisier). It must also explain as much of the snippet as it does for the
    cluster's own spikes (same two-part limit on explained variance). A spike whose
    best fit is not accepted goes to "bad" (-1).
    Kilosort's own label is given the benefit of the doubt: the spike stays where it
    is if its own cluster is acceptable by those limits and removes at least
    ``keep_ratio`` of the signal the best candidate removes. (On spikes far from any
    pulse, pure best-fit disagrees with Kilosort for about a third of spikes, mostly
    between near-identical clusters; with keep_ratio 0.5 that falls below 10%.)
    Clusters whose mean waveform is not local (less than ``min_local_energy`` of its
    energy on the ``n_local`` channels round its peak: noise or artefact clusters)
    are not candidates, so they cannot collect artefact; their spikes are judged
    against the remaining clusters like any other.
    With ``new_units``, the spikes left without a cluster are then grouped by
    waveform (``find_new_units``): a group of at least ``new_unit_min_n`` local,
    mutually similar spikes becomes a new cluster (reason ``new_unit``), numbered
    from max cluster id + 2. These are units that fire after a pulse but have no
    cluster of their own in the sort.
    Two spikes given to the same cluster within ``dedupe_ms`` are one spike detected
    twice: the worse fit is marked ``duplicate`` and also goes to "bad".

    Returns a DataFrame, one row per spike: spike (index into spike_times), sample,
    pulse, latency_ms, bout, polarity, current_ua, ks_cluster, new_cluster (-1 = bad),
    best_fit (the best-fitting cluster, accepted or not), amp, resid, resid_limit,
    n_similar (candidates removing at least 90% as much signal as the best; 1 =
    unambiguous), reason (kept / moved / no_fit / duplicate).
    """
    ids, means, base = wf if wf is not None else mean_waveforms(sort, progress=progress)
    peak = np.abs(means).max(1).argmax(1)
    peak_pos = sort.pos[peak]
    row_of = {int(c): i for i, c in enumerate(ids)}
    local = [np.sort(np.argsort(np.hypot(*(sort.pos - p).T))[:n_local]) for p in peak_pos]
    spike_like = local_energy(means, local) >= min_local_energy
    pulse, lat = sort.latency(sort.st)
    if spike_idx is None:
        sel = np.nonzero((pulse >= 0) & (lat >= 0) & (lat <= window_ms * sort.fs / 1e3))[0]
    else:
        sel = np.sort(np.asarray(spike_idx, np.int64))
    # where each spike is
    pos_path = os.path.join(sort.ks_dir, 'spike_positions.npy')
    if os.path.exists(pos_path):
        spos = np.load(pos_path, mmap_mode='r')[sel][:, :2].astype(float)
    else:
        spos = np.array([peak_pos[row_of[int(c)]] if int(c) in row_of else [np.nan, np.nan]
                         for c in sort.clu[sel]]).reshape(-1, 2)
    pulse = np.maximum(pulse, 0)
    masks = np.stack([sort.valid_mask(s, p) for s, p in zip(sort.st[sel], pulse[sel])]) if len(sel) \
        else np.zeros((0, sort.nt), bool)
    base_cache, limit_cache = {}, {}

    def limit(r, key):
        k = (r, key.tobytes())
        if k not in limit_cache:
            if r not in base_cache:
                b = base[int(ids[r])]
                b = b if len(b) <= n_base else b[np.linspace(0, len(b) - 1, n_base).astype(int)]
                base_cache[r] = sort.snippets(b, local[r]) / sort.noise[local[r]]
            w = means[r][:, local[r]]
            e = float((w ** 2).sum())
            fv = float((w[key] ** 2).sum() / e) if e > 0 else 0.0
            if fv >= min_valid:
                _, res, _, ev = fit_template(base_cache[r], w, key, amp_range, max_shift)
                rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
                limit_cache[k] = (max(np.percentile(res, accept_pct), np.median(res) + accept_sd * rsd(res)),
                                  min(np.percentile(ev, 100 - accept_pct), np.median(ev) - accept_sd * rsd(ev)))
            else:
                limit_cache[k] = (-np.inf, np.inf)
        return limit_cache[k]

    n = len(sel)
    best = np.full(n, -1)
    out = dict(amp=np.full(n, np.nan), resid=np.full(n, np.nan), resid_limit=np.full(n, np.nan),
               cand=np.full(n, -1), own_ratio=np.full(n, np.nan))
    n_acc = np.zeros(n, int)
    if n:
        keys, inv = np.unique(masks, axis=0, return_inverse=True)
        inv = np.ravel(inv)
    else:
        keys, inv = masks, np.zeros(0, int)
    # every candidate is fitted on the same channels (those nearest the spike), so the fits can be compared
    home = np.array([np.argmin(np.hypot(*(sort.pos - p).T)) if np.isfinite(p).all() else -1 for p in spos], int)
    chan_d = np.hypot(sort.pos[:, None, 0] - sort.pos[None, :, 0], sort.pos[:, None, 1] - sort.pos[None, :, 1])
    for ki, key in enumerate(keys):
        m = np.nonzero(inv == ki)[0]
        if not key.any():
            continue
        X = sort.snippets(sort.st[sel[m]]) / sort.noise
        for h in np.unique(home[m]):
            if h < 0:
                continue
            j = np.nonzero(home[m] == h)[0]
            ch = np.sort(np.argsort(chan_d[h])[:n_local])
            cand = np.nonzero((np.hypot(*(peak_pos - sort.pos[h]).T) <= cand_dist_um) & spike_like)[0]
            lims = [limit(r, key) for r in cand]
            cand = np.array([r for r, lm in zip(cand, lims) if np.isfinite(lm[0])], int)
            if not len(cand):
                continue
            Xj = X[j][:, :, ch]
            fits = [fit_template(Xj, means[r][:, ch], key, amp_range, max_shift) for r in cand]
            gain = np.stack([f[2] for f in fits], 1)                       # (n_j, n_cand)
            i = np.arange(len(j))
            # Kilosort's own cluster keeps the spike unless another removes clearly more signal
            own_col = np.array([np.nonzero(ids[cand] == c)[0][0] if c in ids[cand] else -1
                                for c in sort.clu[sel[m[j]]]])
            own_gain = np.where(own_col >= 0, gain[i, np.maximum(own_col, 0)], -np.inf)
            w = gain.argmax(1)
            oc = np.maximum(own_col, 0)
            own_lim = np.array([limit(r, key) for r in cand[oc]])
            own_ok = (np.stack([f[1] for f in fits], 1)[i, oc] <= own_lim[:, 0]) \
                & (np.stack([f[3] for f in fits], 1)[i, oc] >= own_lim[:, 1])
            stay = (own_col >= 0) & own_ok & (own_gain > 0) & (own_gain >= keep_ratio * gain[i, w])
            w = np.where(stay, own_col, w)
            out['own_ratio'][m[j]] = np.where(own_col >= 0, own_gain / np.maximum(gain.max(1), 1e-12), np.nan)
            a, res, ev = (np.stack([f[q] for f in fits], 1)[i, w] for q in (0, 1, 3))
            lim = np.array([limit(r, key) for r in cand[w]])
            ok = (gain[i, w] > 0) & (res <= lim[:, 0]) & (ev >= lim[:, 1])
            jj = m[j]
            # how many candidates explain nearly as much as the winner (1 = unambiguous)
            n_acc[jj] = (gain >= 0.9 * gain.max(1)[:, None]).sum(1)
            out['amp'][jj], out['resid'][jj], out['resid_limit'][jj] = a, res, lim[:, 0]
            best[jj[ok]] = ids[cand[w]][ok]
            out['cand'][jj] = ids[cand[w]]
        if progress and (ki + 1) % 20 == 0:
            print('  reassign: %d/%d blank patterns' % (ki + 1, len(keys)))
    ks = sort.clu[sel].astype(np.int64)
    reason = np.where(best < 0, 'no_fit', np.where(best == ks, 'kept', 'moved')).astype(object)
    # spikes that fit no cluster but resemble each other: units that only fire when stimulated
    if new_units and n:
        lab, fit = find_new_units(sort, sort.st[sel], home, masks, best < 0, chan_d, n_local=n_local,
                                  amp_range=amp_range, max_shift=max_shift, min_valid=min_valid,
                                  min_n=new_unit_min_n, min_ev=new_unit_min_ev)
        got = lab >= 0
        best[got] = int(max(sort.clu.max(), ids.max())) + 2 + lab[got]      # +1 is the "bad" cluster
        reason[got] = 'new_unit'
        out['amp'][got], out['resid'][got] = fit[got, 0], fit[got, 1]
        out['resid_limit'][got] = np.nan
    # the same spike detected twice ends up twice in one cluster: keep the better fit
    gap = int(round(dedupe_ms * sort.fs / 1e3))
    order = np.lexsort((sort.st[sel], best))
    last = -1                                              # last surviving spike of the current cluster
    for i in order:
        if best[i] < 0:
            continue
        if last >= 0 and best[last] == best[i] and sort.st[sel[i]] - sort.st[sel[last]] <= gap:
            if out['resid'][last] <= out['resid'][i]:
                reason[i] = 'duplicate'
                continue
            reason[last] = 'duplicate'
        last = i
    new = np.where(reason == 'duplicate', -1, best)
    return pd.DataFrame(dict(spike=sel, sample=sort.st[sel], pulse=pulse[sel], latency_ms=lat[sel] / sort.fs * 1e3,
                             bout=sort.bout[pulse[sel]], polarity=sort.polarity[pulse[sel]],
                             current_ua=sort.current[pulse[sel]], ks_cluster=ks, new_cluster=new,
                             best_fit=out['cand'], amp=out['amp'], resid=out['resid'],
                             resid_limit=out['resid_limit'], own_ratio=out['own_ratio'], n_similar=n_acc,
                             reason=reason))


def reassign_summary(df):
    """Per cluster: post-stim spikes before and after, kept, gained (and from where), lost, sent to bad."""
    rows = []
    for cid in np.union1d(df.ks_cluster.unique(), df.new_cluster[df.new_cluster >= 0].unique()):
        was, now = df.ks_cluster == cid, df.new_cluster == cid
        src = df.ks_cluster[now & ~was].value_counts()
        rows.append(dict(cluster=int(cid), n_before=int(was.sum()), n_after=int(now.sum()),
                         kept=int((was & now).sum()), gained=int((now & ~was).sum()),
                         lost_to_other=int((was & ~now & (df.new_cluster >= 0)).sum()),
                         to_bad=int((was & (df.reason == 'no_fit')).sum()),
                         duplicates=int((was & (df.reason == 'duplicate')).sum()),
                         gained_from=' '.join('%d:%d' % (c, k) for c, k in src.head(3).items())))
    return pd.DataFrame(rows).sort_values('n_after', ascending=False).reset_index(drop=True)


def run_stim_reassign(ks_dir, by='clusters', write=True, progress=True, **kw):
    """Reassign post-stim spikes and (``write``) save, without touching anything phy reads:

    stim_reassign.csv           one row per post-stim spike (see ``reassign_stim_spikes``)
    stim_reassign_units.csv     one row per cluster (see ``reassign_summary``)
    spike_clusters_stimfix.npy  a copy of spike_clusters.npy with the new labels; the
                                "bad" spikes get one new cluster id, saved in
                                stim_reassign_bad_id.txt
    """
    sort = Sort(ks_dir, by=by)
    if not len(sort.onsets):
        raise ValueError('no delivered stim pulses in %s' % os.path.join(ks_dir, 'events.csv'))
    df = reassign_stim_spikes(sort, progress=progress, **kw)
    units = reassign_summary(df)
    bad_id = int(sort.clu.max()) + 1
    if write:
        df.to_csv(os.path.join(ks_dir, 'stim_reassign.csv'), index=False)
        units.to_csv(os.path.join(ks_dir, 'stim_reassign_units.csv'), index=False)
        fixed = np.array(sort.clu)
        fixed[df.spike.values] = np.where(df.new_cluster.values >= 0, df.new_cluster.values, bad_id)
        np.save(os.path.join(ks_dir, 'spike_clusters_stimfix.npy'), fixed)
        with open(os.path.join(ks_dir, 'stim_reassign_bad_id.txt'), 'w') as f:
            f.write('%d\n' % bad_id)
    return dict(spikes=df, units=units, bad_id=bad_id, sort=sort)


# ---------------------------------------------------------------------------
# Looking at the result
# ---------------------------------------------------------------------------

VERDICT_COLORS = dict(ok='#0072B2', other_unit='#E69F00', artifact='#D55E00', bad_fit='#CC79A7', ambiguous='#009E73',
                      unscorable='#7F7F7F')


def plot_stim_spikes(ks_dir, cluster, out=None, n_chan=6, max_traces=60, uv_per_count=0.195, sort=None,
                     spikes=None, seed=0):
    """One figure for a cluster: its post-stim spikes grouped by verdict, over its baseline waveform.

    One panel per verdict present: the spikes' snippets (thin, coloured) on the
    ``n_chan`` channels nearest the unit's peak, stacked by depth, with the mean
    waveform of the cluster's spikes far from any pulse in black. Flat stretches
    are the blank. The last panel shows every post-stim spike as latency against
    pulse number. Saved to ``out`` if given (default name when ``out`` is a folder:
    stim_spikes_cluster<id>.png). Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    sort = Sort(ks_dir) if sort is None else sort
    sp = pd.read_csv(os.path.join(ks_dir, 'stim_spike_check.csv')) if spikes is None else spikes
    sp = sp[sp.cluster == cluster]
    if not len(sp):
        raise ValueError('cluster %s has no post-stim spikes in stim_spike_check.csv' % cluster)
    idx = np.nonzero(sort.clu == cluster)[0]
    idx = idx[sort.far_from_stim(sort.st[idx])]
    if len(idx) > 300:
        idx = rng.choice(idx, 300, replace=False)
    mean = sort.snippets(sort.st[idx]).mean(0) * uv_per_count if len(idx) else np.zeros((sort.nt, sort.n_chan))
    pk = np.abs(mean).max(0).argmax() if len(idx) else int(np.abs(sort.snippets(sp['sample'].values)).max(1).mean(0).argmax())
    d = np.hypot(*(sort.pos - sort.pos[pk]).T)
    ch = np.argsort(d)[:n_chan]
    ch = ch[np.argsort(sort.pos[ch, 1], kind='stable')]                 # bottom to top
    present = [v for v in VERDICTS if (sp.verdict == v).any()]
    step = max(1.2 * np.ptp(mean[:, ch]), 60.0)
    t = (np.arange(sort.nt) - sort.n0) / sort.fs * 1e3
    fig, axes = plt.subplots(1, len(present) + 1, figsize=(2.6 * len(present) + 4.2, 5.2),
                             gridspec_kw=dict(width_ratios=[1] * len(present) + [1.6]))
    for ax, v in zip(axes, present):
        g = sp[sp.verdict == v]
        s = g['sample'].values
        if len(s) > max_traces:
            s = rng.choice(s, max_traces, replace=False)
        X = sort.snippets(s, ch) * uv_per_count
        for k in range(len(ch)):
            ax.plot(t, X[:, :, k].T + k * step, color=VERDICT_COLORS[v], lw=0.5, alpha=0.35)
            ax.plot(t, mean[:, ch[k]] + k * step, color='k', lw=1.4)
        ax.set_title('%s  (n=%d)' % (v, len(g)), fontsize=10, color='k')
        ax.set_yticks(np.arange(len(ch)) * step)
        ax.set_yticklabels(['ch %d' % c for c in ch] if ax is axes[0] else [])
        ax.set_ylim(-step, len(ch) * step)
        ax.set_xlabel('ms from spike')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].plot([t[0], t[0]], [-0.9 * step, -0.9 * step + 100], color='k', lw=2)
    axes[0].text(t[0] + 0.05, -0.9 * step + 50, '100 µV', va='center', fontsize=8)
    ax = axes[-1]
    for v in present:
        g = sp[sp.verdict == v]
        ax.scatter(g.latency_ms, g.pulse, s=9, color=VERDICT_COLORS[v], label='%s (%d)' % (v, len(g)), linewidths=0)
    if len(sort.blank):
        ax.axvspan(0, float(np.median(sort.blank[:, 1] - sort.onsets)) / sort.fs * 1e3, color='0.9', lw=0, zorder=0)
    ax.set_xlim(0, max(float(sp.latency_ms.max()), 1.0) * 1.02)
    ax.set_xlabel('ms after pulse (grey: blanked)')
    ax.set_ylabel('pulse number')
    ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.suptitle('cluster %s: post-stim spikes by verdict (black: mean waveform away from stim)' % cluster, fontsize=11)
    fig.tight_layout()
    if out:
        if os.path.isdir(out):
            out = os.path.join(out, 'stim_spikes_cluster%s.png' % cluster)
        fig.savefig(out, dpi=130)
    return fig


REASSIGN_GROUPS = (('kept', '#0072B2'), ('gained', '#009E73'), ('moved out', '#E69F00'),
                   ('bad', '#D55E00'), ('duplicate', '#7F7F7F'))


def plot_stim_reassign(ks_dir, cluster, out=None, n_chan=6, max_traces=60, uv_per_count=0.195, sort=None,
                       spikes=None, seed=0):
    """One figure for a cluster: what the reassignment did with its post-stim spikes.

    Panels (only those with spikes): kept (Kilosort's label confirmed), gained
    (given to this cluster from another), moved out (given to another cluster),
    bad (fits no cluster), duplicate (second detection of a spike already
    counted). Snippets are drawn thin and coloured on the ``n_chan`` channels
    nearest the unit's peak, over the cluster's mean waveform away from stim
    (black). In "moved out" the dashed line is the mean waveform of the cluster
    most of them went to. The last panel shows latency against pulse number.
    Saved to ``out`` if given (a folder gets stim_reassign_cluster<id>.png).
    """
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    sort = Sort(ks_dir) if sort is None else sort
    df = pd.read_csv(os.path.join(ks_dir, 'stim_reassign.csv')) if spikes is None else spikes
    was, now = df.ks_cluster == cluster, df.new_cluster == cluster
    groups = {'kept': df[was & now], 'gained': df[now & ~was],
              'moved out': df[was & df.reason.isin(['moved', 'new_unit'])],
              'bad': df[was & (df.reason == 'no_fit')],
              'duplicate': df[was & (df.reason == 'duplicate')]}
    present = [(k, c) for k, c in REASSIGN_GROUPS if len(groups[k])]
    if not present:
        raise ValueError('cluster %s has no post-stim spikes in stim_reassign.csv' % cluster)

    def mean_of(cid):
        idx = np.nonzero(sort.clu == cid)[0]
        idx = idx[sort.far_from_stim(sort.st[idx])]
        if len(idx) > 300:
            idx = rng.choice(idx, 300, replace=False)
        return sort.snippets(sort.st[idx]).mean(0) * uv_per_count if len(idx) else None

    mean = mean_of(cluster)
    if mean is None:                                       # a new stim-only unit: use its own post-stim spikes
        own = groups['gained'] if len(groups['gained']) else pd.concat(groups.values())
        mean = sort.snippets(own['sample'].values).mean(0) * uv_per_count
        pk = int(np.abs(mean).max(0).argmax())
    else:
        pk = int(np.abs(mean).max(0).argmax())
    ch = np.argsort(np.hypot(*(sort.pos - sort.pos[pk]).T))[:n_chan]
    ch = ch[np.argsort(sort.pos[ch, 1], kind='stable')]
    dest = groups['moved out'].new_cluster.value_counts()
    dest_mean = mean_of(int(dest.index[0])) if len(dest) else None
    step = max(1.2 * np.ptp(mean[:, ch]), 60.0)
    t = (np.arange(sort.nt) - sort.n0) / sort.fs * 1e3
    fig, axes = plt.subplots(1, len(present) + 1, figsize=(2.6 * len(present) + 4.4, 5.2),
                             gridspec_kw=dict(width_ratios=[1] * len(present) + [1.6]))
    for ax, (name, color) in zip(axes, present):
        g = groups[name]
        s = g['sample'].values
        if len(s) > max_traces:
            s = rng.choice(s, max_traces, replace=False)
        X = sort.snippets(s, ch) * uv_per_count
        for k in range(len(ch)):
            ax.plot(t, X[:, :, k].T + k * step, color=color, lw=0.5, alpha=0.35)
            ax.plot(t, mean[:, ch[k]] + k * step, color='k', lw=1.4)
            if name == 'moved out' and dest_mean is not None:
                ax.plot(t, dest_mean[:, ch[k]] + k * step, color='k', lw=1.0, ls='--')
        title = '%s  (n=%d)' % (name, len(g))
        if name == 'moved out' and len(dest):
            title += '\nmost to %d (%d)' % (dest.index[0], dest.iloc[0])
        if name == 'gained':
            src = g.ks_cluster.value_counts()
            title += '\nmost from %d (%d)' % (src.index[0], src.iloc[0])
        ax.set_title(title, fontsize=10)
        ax.set_yticks(np.arange(len(ch)) * step)
        ax.set_yticklabels(['ch %d' % c for c in ch] if ax is axes[0] else [])
        ax.set_ylim(-step, len(ch) * step)
        ax.set_xlabel('ms from spike')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].plot([t[0], t[0]], [-0.9 * step, -0.9 * step + 100], color='k', lw=2)
    axes[0].text(t[0] + 0.05, -0.9 * step + 50, '100 µV', va='center', fontsize=8)
    ax = axes[-1]
    for name, color in present:
        g = groups[name]
        ax.scatter(g.latency_ms, g.pulse, s=9, color=color, label='%s (%d)' % (name, len(g)), linewidths=0)
    if len(sort.blank):
        ax.axvspan(0, float(np.median(sort.blank[:, 1] - sort.onsets)) / sort.fs * 1e3, color='0.9', lw=0, zorder=0)
    ax.set_xlim(0, max(float(pd.concat(groups.values()).latency_ms.max()), 1.0) * 1.02)
    ax.set_xlabel('ms after pulse (grey: blanked)')
    ax.set_ylabel('pulse number')
    ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.suptitle('cluster %s: post-stim spikes after reassignment (black: mean waveform away from stim)' % cluster,
                 fontsize=11)
    fig.tight_layout()
    if out:
        if os.path.isdir(out):
            out = os.path.join(out, 'stim_reassign_cluster%s.png' % cluster)
        fig.savefig(out, dpi=130)
    return fig
