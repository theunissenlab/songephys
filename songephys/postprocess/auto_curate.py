"""First-pass curation suggestions for an uncurated Kilosort 4 output

Reproduces the rules of the hand-run first pass on the Sapp42m sites (see
``AUTO_CURATION_GUIDE.md``) as one module. For every cluster it suggests a label
(good / mua / noise / unsure), an action (merge, duplicate, split) and a note with
the numbers behind both, and writes them as phy columns::

    cluster_claude_label.tsv   claude_label    good / mua / noise / unsure
    cluster_claude_action.tsv  claude_action   'merge 12', 'merge? 12', 'duplicate of 12', 'split?'
    cluster_claude_note.tsv    claude_note     '; '-joined reasons; 'REVIEW: ...' where a person should decide

phy's own files (cluster_group.tsv, spike_clusters.npy, .phy/) are never touched,
and nothing is merged or split: those are suggestions for the person curating.

Stages (all thresholds are fields of :class:`Params`)

1. ``unit_metrics``     ISI / ACG refractoriness, stim locking, mean waveform read
                        from the site binary and its shape (guide section 3)
2. ``label_units``      rule labels (4.1), plus the cases manual curation showed the
                        rules get wrong, flagged for review instead (section 6)
3. ``merge_pairs``      first-pass candidate pairs from similar_templates (4.2)
   ``merge_test``       drift-aware waveform match + cross-refractory test (4.3)
   ``pair_check``       duplicate fraction, CCG refractoriness, activity overlap (4.4)
   ``decide_pairs``     turns those into merge / merge? / duplicate actions
4. ``split_candidates`` PC bimodality with sub-clusters that are not mutually refractory (4.5)

Everything is saved in ``<ks_dir>/claude_qc/`` (metrics.csv, waveforms.npz,
merge_pairs.csv, merge3.csv, splits.csv, labels.csv, contact sheets, report.html).

Usage::

    from songephys.postprocess.auto_curate import auto_curate
    res = auto_curate('sites/<site>/ks4_xxx')                  # writes the phy columns
    res = auto_curate('sites/<site>/ks4_xxx', write_phy=False) # claude_qc/ only

or ``python -m songephys.cli auto-curate <site_dir> -d <ksdir>``.

Probes. The rules were set on linear Intan probes with a 20 um pitch, and those give the same
results as ever. For a probe with several shanks or several sites per row (Neuropixels), found from
channel_shanks.npy and channel_positions.npy (see :func:`resolve_params`):

* neighbouring channels are the nearest in 2-D on the same shank, and units on different shanks
  are never compared;
* the drift shift moves whole rows of the probe's own pitch, each column onto itself;
* footprint limits are in um of shank: channels x um of shank per site (20 on a linear probe,
  7.5 with two sites per 15 um row);
* bursting neurons are not called multi-unit for their bursts (``burst_rule``): many units in the avian
  auditory forebrain fire again 0.8-1.5 ms after a spike, inside the 0-1.5 ms window of the ACG ratio. A
  unit that fails that ratio is still good when its own ACG is nearly empty at 0.3-0.7 ms compared with
  its burst peak and its SNR is high enough. Set on one site's hand labels (261222, 77 units).

The uV scale comes from the SpikeGLX .meta next to the binary; see :func:`uv_per_count`.
Shanks are numbered as in channel_shanks.npy: 1-4 for the npx pipeline (SpikeGLX's 0-3, plus 1).
"""
import datetime
import html
import os
import re
import shutil
import time
import warnings
from dataclasses import asdict, dataclass, replace
from typing import Optional

import numpy as np
import pandas as pd

INTAN_UV = 0.195            # uV per count of the Intan site binaries
LINEAR_PITCH_UM = 20.0      # pitch of the linear probes the rules were set on

LABELS = ('good', 'mua', 'noise', 'unsure')
LABEL_COLOURS = {'good': '#1a7f37', 'mua': '#9a6700', 'noise': '#6e7781', 'unsure': '#0969da'}


def _ratio(v, cap=100):
    """A ratio for people to read: '0.12', '>100' when the denominator was ~0, 'n/a' for NaN."""
    if v is None or not np.isfinite(v):
        return 'n/a'
    return '>%d' % cap if v >= cap else '%.2f' % v


@dataclass
class Params:
    """Every threshold the rules use. Defaults are the values used by hand on the
    Sapp42m H13/H15 Intan sites; the 40 uV and ACG-ratio cut-offs are site-relative."""
    gain_uv: Optional[float] = None      # uV per binary count; None: from the recording (uv_per_count)
    pitch_um: Optional[float] = None     # row spacing; None: from the probe (20 if linear)
    um_per_site: Optional[float] = None  # um of shank per site; None: from the probe (20 if linear)
    # --- stage 1: waveforms and spike-train metrics
    n_waveforms: int = 200
    pre: int = 30                        # samples before / after the spike time
    post: int = 60
    margin: int = 90                     # extra samples read each side for filtering
    hp_hz: float = 300.0
    stim_excl_after_ms: float = 12.0     # spikes this close after / before a pulse are left out of the mean waveform
    stim_excl_before_ms: float = 4.0
    min_clean_spikes: int = 20           # fewer clean spikes than this: use all spikes
    acg_max_spikes: int = 200000
    ccg_max_spikes: int = 50000
    presence_bin_s: float = 600.0
    footprint_frac: float = 0.3          # channels with ptp above this share of the peak's
    consistency_max_um: float = 80.0
    # --- stage 2: labels (4.1)
    ref_bad: float = 0.25                # ACG ratio above which there is no refractory period
    ref_fair: float = 0.1                # ... partly refractory
    min_exp_c: float = 10.0              # expected 0-1.5 ms count below this: too few spikes to judge
    noise_ptp_uv: float = 1000.0
    stim_frac_noise: float = 0.05        # share of spikes 2-4 ms after a pulse
    min_consistency: float = 0.2
    max_lobes: int = 4
    min_centre_frac: float = 0.6
    mua_ptp_uv: float = 40.0
    # --- stage 2: review rules (section 6)
    pos_mua_ptp_uv: float = 100.0        # large positive-going unit with a rhythmic ACG: mua, not noise
    pos_mua_max_footprint_um: float = 120.0  # 6 channels of a 20 um linear probe
    acg_peak_min_ms: float = 10.0
    acg_peak_max_ms: float = 50.0
    acg_peak_ratio: float = 1.2          # smoothed ACG peak over its 10-50 ms mean
    pos_small_min_consistency: float = 0.5   # small clean positive-going unit with fair ISI: mua
    pos_small_max_lobes: int = 3
    shallow_max_ptp_uv: float = 70.0     # good unit this small with a broad waveform ('broad shallow wave'): review
    broad_min_halfwidth_ms: float = 0.25
    broad_min_t2p_ms: float = 0.7
    short_isi_mode_ms: float = 2.0       # good unit whose ISI histogram peaks below this: unsure
    shape_review: Optional[bool] = None  # flag (never relabel) the two shapes below; None: only on non-linear probes
    narrow_max_halfwidth_ms: float = 0.25    # positive-going noise unit this narrow: may be a real spike
    slow_max_centre_frac: float = 0.7        # good unit with less of its energy than this around the spike,
    slow_min_halfwidth_ms: float = 0.25      # and at least this wide: may be a slow wave
    burst_rule: Optional[bool] = None    # units that fail the ACG ratio only because they burst are good; None: only
    burst_lo_ms: float = 0.3             # on non-linear probes. ACG rate between these lags (Kilosort 4 removes repeats
    burst_hi_ms: float = 0.7             # within 0.25 ms) over the unit's ACG peak at burst_hi_ms - 10 ms:
    burst_max_dip: float = 0.25          # at most this
    burst_sure_dip: float = 0.15         # above this the unit is good but goes to review
    burst_min_snr: float = 5.5           # and at least this SNR, as a clean dip alone also passes small mixed units
    evoked_min_latency_ms: float = 3.0   # stim-locked spikes at or after this median latency, with
    evoked_max_jitter_ms: float = 1.0    # p90 - p10 below this, look evoked rather than artefact
    stim_lock_ratio: float = 3.0         # 2-4 ms count over Poisson above this (and at least
    stim_min_spikes: int = 20            # this many spikes 2-4 ms after pulses): report latencies
    # --- stage 3: merge candidates, first pass (4.2)
    sim_min: float = 0.5
    sim_neighbours: int = 7
    pair_max_dy: float = 100.0
    pair_min_wf: float = 0.8
    pair_merged_acg_wf: float = 0.85
    # --- stage 3: drift-aware merge test (4.3)
    m3_max_dy: float = 40.0
    m3_min_spikes: int = 100
    m3_min_wf: float = 0.9
    m3_shift_um: float = 40.0            # shifts up to this, in whole rows
    m3_supp_frac: float = 0.35
    m3_active_frac: float = 0.15
    m3_min_exp: float = 8.0
    m3_max_score: float = 0.6
    handoff_tc: float = 0.0              # hand-off: activity overlap (minutes both active / the fewer active
    handoff_max_overlap: float = 0.25    # minutes of the two) at most this, and time correlation below handoff_tc,
    handoff_strong_tc: float = -0.7      # or a time correlation this negative with overlap up to
    handoff_strong_max_overlap: float = 0.5
    # --- stage 3: pair decisions (4.4)
    dup_frac: float = 0.8
    handoff_max_dy: float = 40.0
    handoff_amp_ratio: float = 1.3
    different_note_wf: float = 0.95
    # --- stage 4: splits (4.5)
    split_min_spikes: int = 1000
    split_run: int = 500
    split_n_runs: int = 24
    split_valley: float = 0.35
    split_dprime: float = 4.0
    split_x_ref: float = 0.4
    split_x_exp: float = 8.0
    split_frac_sd: float = 0.35
    split_min_ptp: float = 50.0
    split_max_footprint_um: float = 400.0    # 20 channels of a 20 um linear probe
    split_drift_tc: float = 0.3


# ----------------------------------------------------------------------------- loading

def read_params_py(ks_dir):
    ns = {}
    path = os.path.join(ks_dir, 'params.py')
    if os.path.exists(path):
        with open(path) as f:
            exec(f.read(), {}, ns)
    return ns


def uv_per_count(dat_path):
    """uV per count of a binary. SpikeGLX / CatGT files: from the .meta next to them, and an error
    if it is missing or incomplete. Anything else is an Intan site binary (0.195)."""
    from ..npx.spikeglx import read_meta
    path = str(dat_path or '')
    meta_path = os.path.splitext(path)[0] + '.meta'
    if not os.path.exists(meta_path):
        if re.search(r'\.(ap|lf|nidq|obx\d*)\.bin$', path) or re.search(r'\.imec\d*\.', os.path.basename(path)):
            raise ValueError('%s looks like a SpikeGLX file but has no .meta next to it, so its uV scale is unknown: '
                             'restore the .meta or set Params(gain_uv=...)' % path)
        return INTAN_UV
    meta = read_meta(meta_path)
    gain = 'imChan0lfGain' if path.endswith('.lf.bin') else 'imChan0apGain'
    missing = [k for k in ('imAiRangeMax', 'imMaxInt', gain) if k not in meta]
    if missing:
        raise ValueError('%s has no %s, so the uV scale is unknown: set Params(gain_uv=...)'
                         % (meta_path, ', '.join(missing)))
    return float(meta['imAiRangeMax']) / float(meta['imMaxInt']) / float(meta[gain]) * 1e6


def probe_layout(pos, shank):
    """(linear, row pitch in um, um of shank per site). Linear = one shank with no two sites at
    the same depth: the rules then work on depth alone, with the 20 um they were set on."""
    if len(np.unique(shank)) == 1 and len(np.unique(pos[:, 1])) == len(pos):
        return True, LINEAR_PITCH_UM, LINEAR_PITCH_UM
    gaps, per_row = [], 1
    for s in np.unique(shank):
        y, n = np.unique(np.round(pos[shank == s, 1], 3), return_counts=True)
        gaps.extend(np.diff(y))
        per_row = max(per_row, int(n.max()))
    pitch = float(min(gaps)) if gaps else LINEAR_PITCH_UM
    return False, pitch, pitch / per_row


def resolve_params(p, sort):
    """p with the scale and probe spacing that were left as None filled in for this sort."""
    p = p or Params()
    new = {}
    if p.gain_uv is None:
        new['gain_uv'] = uv_per_count(sort.dat_path)
    if p.pitch_um is None:
        new['pitch_um'] = sort.pitch_um
    if p.um_per_site is None:
        new['um_per_site'] = sort.um_per_site
    if p.shape_review is None:
        new['shape_review'] = not sort.linear
    if p.burst_rule is None:
        new['burst_rule'] = not sort.linear
    return replace(p, **new) if new else p


class Sort:
    """A Kilosort output folder: spike times grouped by cluster, probe geometry, stim pulses.

    ids : 'clusters' (spike_clusters.npy) or 'templates' (spike_templates.npy, Kilosort's
          original clusters; for comparing against a sort that phy has since changed).
    The rules need cluster id == template id; with ids='clusters' a sort that phy has
    changed raises ValueError.
    """

    def __init__(self, ks_dir, ids='clusters', n_channels=None, dat_path=None):
        self.ks_dir = ks_dir
        load = lambda f: np.load(os.path.join(ks_dir, f))
        prm = read_params_py(ks_dir)
        self.fs = float(prm.get('sample_rate', 30000.0))
        self.n_channels = int(n_channels or prm.get('n_channels_dat', 0)) or None
        dp = dat_path or prm.get('dat_path')
        if isinstance(dp, (list, tuple)):
            dp = dp[0] if len(dp) else None
        if dp and not os.path.isabs(dp):
            dp = os.path.join(ks_dir, dp)
        self.dat_path = dp
        self.st = load('spike_times.npy').astype(np.int64).ravel()
        clu = load('spike_clusters.npy').ravel()
        tmpl = load('spike_templates.npy').ravel() if os.path.exists(os.path.join(ks_dir, 'spike_templates.npy')) else clu
        self.curated = not np.array_equal(clu, tmpl)
        if ids == 'clusters' and self.curated:
            raise ValueError('%s: spike_clusters.npy no longer matches spike_templates.npy (phy has merged or split '
                             'clusters). The rules need an uncurated sort; use ids="templates" (--templates) to run on '
                             "Kilosort's original clusters without writing phy columns." % ks_dir)
        self.ids_kind = ids
        self.clu = clu if ids == 'clusters' else tmpl
        self.amps = load('amplitudes.npy').ravel()
        self.pos = load('channel_positions.npy').astype(float)
        self.chmap = load('channel_map.npy').ravel().astype(int)
        sh_path = os.path.join(ks_dir, 'channel_shanks.npy')
        self.shank = load('channel_shanks.npy').ravel().astype(int) if os.path.exists(sh_path) else np.zeros(len(self.pos), int)
        self.linear, self.pitch_um, self.um_per_site = probe_layout(self.pos, self.shank)
        self.multi_shank = len(np.unique(self.shank)) > 1
        self.T = int(self.st.max()) + 1
        if self.dat_path and os.path.exists(self.dat_path) and self.n_channels:
            self.T = os.path.getsize(self.dat_path) // (2 * self.n_channels)
        order = np.lexsort((self.st, self.clu))
        self.cids, s0 = np.unique(self.clu[order], return_index=True)
        s1 = np.r_[s0[1:], len(order)]
        self._index = {int(c): order[a:b] for c, a, b in zip(self.cids, s0, s1)}
        st_by = self.st[order]                      # spike times grouped by cluster: times(c) is a view
        self._times = {int(c): st_by[a:b] for c, a, b in zip(self.cids, s0, s1)}
        self.cids = self.cids.astype(int)
        self.stim, self.stim_pol = np.zeros(0, np.int64), np.zeros(0, object)
        ev_path = os.path.join(ks_dir, 'events.csv')
        if os.path.exists(ev_path):
            ev = pd.read_csv(ev_path)
            if 'event' in ev and 'sample' in ev:
                s = ev[ev.event == 'stim'].sort_values('sample')
                self.stim = s['sample'].values.astype(np.int64)
                self.stim_pol = s['polarity'].astype(str).values if 'polarity' in s else np.full(len(s), '?', object)
        ksl = os.path.join(ks_dir, 'cluster_KSLabel.tsv')
        self.ks_label = pd.read_csv(ksl, sep='\t').set_index('cluster_id').KSLabel if os.path.exists(ksl) else None

    def index(self, c):
        return self._index[int(c)]

    def times(self, c):
        return self._times[int(c)]

    def memmap(self):
        if not (self.dat_path and os.path.exists(self.dat_path)):
            raise FileNotFoundError('site binary not found: %r (dat_path in params.py)' % self.dat_path)
        if not self.n_channels:
            raise ValueError('channel count unknown: set n_channels_dat in params.py or pass n_channels')
        return np.memmap(self.dat_path, np.int16, 'r', shape=(self.T, self.n_channels))


def channel_distance(pos, shank, ch):
    """Distance (um) of every channel from ch; shank None = linear probe, depth only."""
    dy = np.abs(pos[:, 1] - pos[ch, 1])
    if shank is None:
        return dy
    return np.where(shank == shank[ch], np.hypot(pos[:, 0] - pos[ch, 0], dy), np.inf)


def add_shank(m, sort):
    """shank column (of the peak channel) for probes with several shanks; -1 without a waveform."""
    if sort.multi_shank:
        m = m.copy()
        m['shank'] = [int(sort.shank[int(c)]) if np.isfinite(c) else -1 for c in m.peak_ch]
    return m


# ----------------------------------------------------------------------------- spike-train measures

def _sub(t, nmax, rng):
    return t if len(t) <= nmax else np.sort(rng.choice(t, nmax, replace=False))


def acg_one_sided(t, fs, max_ms=50.0, bin_ms=0.5, nmax=200000, rng=None):
    """One-sided ACG, 0-max_ms in bin_ms bins, self-count removed, from up to nmax
    reference spikes and scaled back to all spikes. t must be sorted."""
    rng = np.random.default_rng(0) if rng is None else rng
    edges = np.arange(0, max_ms + bin_ms / 2, bin_ms) * fs / 1000
    sub = _sub(t, nmax, rng)
    if len(sub) == 0:
        return np.zeros(len(edges) - 1)
    g = ccg_counts(sub, t, edges)
    g[0] -= len(sub)
    return g * (len(t) / len(sub))


def refractoriness(acg):
    """ACG ratio of guide 3: ref = mean(0-1.5 ms) / shoulder, where the shoulder is the
    larger of the 10-50 ms mean and the busiest 5 ms window. Returns (ref, shoulder, exp_c)."""
    acg = np.asarray(acg, float)
    cen = acg[:3].mean()
    win = max(acg[a:a + 10].mean() for a in range(5, 95, 5))
    sh = max(acg[20:100].mean(), win)
    return cen / max(sh, 1e-9), sh, 3 * sh


def burst_dip(t, fs, p, bin_ms=0.1):
    """How empty the ACG is just after a spike compared with the unit's own bursts. Returns (dip, peak_ms,
    expected): the mean ACG over burst_lo_ms - burst_hi_ms divided by its reference, which is the larger of the
    0.3 ms-smoothed peak between burst_hi_ms and 10 ms and the 10-50 ms mean; where that peak is; and the count
    expected in the window at the reference rate. Near 0 for one neuron, bursting or not. t must be sorted."""
    if len(t) < 2:
        return np.nan, np.nan, 0.0
    edges = np.round(np.arange(0, 50 + bin_ms / 2, bin_ms) * fs / 1000) - 0.5     # lags are whole samples: keep them off the edges
    g = ccg_counts(t, t, edges).astype(float)
    a, b, c = (int(round(x / bin_ms)) for x in (p.burst_lo_ms, p.burst_hi_ms, 10.0))
    s = np.convolve(g[:c + 1], np.ones(3) / 3, 'same')[b:c]
    ref = max(s.max(), g[c:].mean())
    if ref <= 0:
        return np.nan, np.nan, 0.0
    return g[a:b].mean() / ref, (b + int(np.argmax(s)) + 0.5) * bin_ms, ref * (b - a)


def add_burst(m, sort, p):
    """Columns burst_dip, burst_peak_ms and burst_exp, only when the burst rule is on."""
    if not p.burst_rule:
        return m
    v = [burst_dip(sort.times(c), sort.fs, p) for c in m.cluster_id]
    return m.assign(**{k: [x[i] for x in v] for i, k in enumerate(('burst_dip', 'burst_peak_ms', 'burst_exp'))})


def bursts_ok(r, p):
    """True for a unit that is quiet right after each spike relative to its own bursts, with a clear spike."""
    return bool(p.burst_rule and r.negative and r.get('burst_exp', 0) >= p.min_exp_c
                and r.get('burst_dip', np.nan) <= p.burst_max_dip and r.get('snr', np.nan) >= p.burst_min_snr)


def acg_peak(acg, p):
    """Location (ms) and height of the 5 ms-smoothed ACG's peak within acg_peak_min_ms -
    acg_peak_max_ms, the height relative to the ACG's mean over that window."""
    acg = np.asarray(acg, float)
    s = np.convolve(acg, np.ones(10) / 10, 'same')
    i0, i1 = int(p.acg_peak_min_ms / 0.5), min(int(p.acg_peak_max_ms / 0.5), len(acg))
    i = i0 + int(np.argmax(s[i0:i1]))
    return (i + 0.5) * 0.5, s[i] / max(acg[i0:i1].mean(), 1e-9)


def add_acg_features(m, W, p):
    """ACG peak columns from the stored ACGs (so stored metrics stay reusable when the rule changes)."""
    m = m.copy()
    ci = {int(c): i for i, c in enumerate(W['cids'])}
    pk = np.array([acg_peak(W['acg'][ci[int(c)]], p) for c in m.cluster_id])
    m['acg_peak_ms'], m['acg_peak_ratio'] = pk[:, 0], pk[:, 1]
    return m


def stim_lock(t, stim, fs, T, w0_ms, w1_ms):
    """Spikes w0-w1 ms after the pulses, and that count over the Poisson expectation."""
    if len(stim) == 0 or len(t) == 0:
        return 0, 0.0
    lo = np.searchsorted(t, stim + int(w0_ms * fs / 1000))
    hi = np.searchsorted(t, stim + int(w1_ms * fs / 1000))
    obs = int((hi - lo).sum())
    rate = len(t) / T
    return obs, obs / (rate * len(stim) * (w1_ms - w0_ms) * fs / 1000 + 1e-12)


def stim_latencies(t, stim, pol, fs, w0_ms=1.5, w1_ms=5.0):
    """Latency (ms) of each spike w0-w1 ms after its preceding pulse; the pulse index and polarity."""
    if len(stim) == 0 or len(t) == 0:
        return np.zeros(0), np.zeros(0, int), np.zeros(0, object)
    j = np.searchsorted(stim, t, 'right') - 1
    ok = j >= 0
    lat = np.full(len(t), np.nan)
    lat[ok] = (t[ok] - stim[j[ok]]) / fs * 1000
    sel = ok & (lat >= w0_ms) & (lat < w1_ms)
    return lat[sel], j[sel], np.asarray(pol)[j[sel]]


def ccg_counts(x, y, lags, chunk=200000):
    """Spikes of y at each [lags[k], lags[k+1]) sample offset from the spikes of x (both sorted).
    Finds each x spike's neighbours in the whole window once and histograms the offsets."""
    lags = np.asarray(lags)
    nb = len(lags) - 1
    out = np.zeros(nb)
    for i in range(0, len(x), chunk):
        xc = x[i:i + chunk]
        lo = np.searchsorted(y, xc + lags[0])
        n = np.searchsorted(y, xc + lags[-1]) - lo
        tot = int(n.sum())
        if tot == 0:
            continue
        first = np.repeat(lo - np.r_[0, np.cumsum(n)[:-1]], n)
        d = y[first + np.arange(tot)] - np.repeat(xc, n)
        out += np.bincount(np.searchsorted(lags, d, 'right') - 1, minlength=nb)[:nb]
    return out


def pair_check(ta, tb, fs, nmax=50000, rng=None):
    """Guide 4.4: dup = share of the smaller unit's spikes with a spike of the other within
    +-0.5 ms; ref = CCG at 0.5-1.5 ms (per ms, both sides) over its 5-20 ms baseline."""
    rng = np.random.default_rng(0) if rng is None else rng
    x, y = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    x = _sub(x, nmax, rng)
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan
    ms = fs / 1000
    cnt = lambda lo, hi: (np.searchsorted(y, x + int(round(hi * ms))) - np.searchsorted(y, x + int(round(lo * ms)))).sum()
    dup = cnt(-0.5, 0.5 + 1 / ms) / len(x)
    r = (cnt(0.5, 1.5 + 1 / ms) + cnt(-1.5, -0.5 + 1 / ms)) / 2
    base = (cnt(5.0, 20.0 + 1 / ms) + cnt(-20.0, -5.0 + 1 / ms)) / 30
    return float(dup), float(r / max(base, 1e-9))


def activity_strip(t, T, bin_samples):
    """Spike count per time bin as a one-line text strip (' ' none ... '@' busiest)."""
    nb = int(T // bin_samples) + 1
    h = np.bincount((t // bin_samples).astype(int), minlength=nb)[:nb]
    h = h / max(h.max(), 1)
    return ''.join(' .:-=+*#%@'[min(9, int(10 * v))] for v in h)


# ----------------------------------------------------------------------------- waveforms

def read_snippets(dat, times, chmap, p, fs):
    """Band-passed, CAR'd snippets in uV, shape (k, pre+post, len(chmap))."""
    from scipy.signal import butter, sosfiltfilt
    lo, hi = p.pre + p.margin, p.post + p.margin
    snip = np.stack([np.asarray(dat[s - lo:s + hi])[:, chmap] for s in times]).astype(np.float32)
    sos = butter(3, p.hp_hz, 'hp', fs=fs, output='sos')
    snip = sosfiltfilt(sos, snip, axis=1)[:, p.margin:p.margin + p.pre + p.post] * p.gain_uv
    snip -= np.median(snip, axis=2, keepdims=True)
    return snip.astype(np.float32)


def waveform_spike_times(t, stim, T, p, fs, rng):
    """Up to n_waveforms spikes away from the file edges and from stim pulses."""
    edge = (t > p.margin + p.pre) & (t < T - p.margin - p.post)
    ok = edge.copy()
    if len(stim):
        j = np.searchsorted(stim, t)
        dprev = t - stim[np.clip(j - 1, 0, len(stim) - 1)]
        dnext = stim[np.clip(j, 0, len(stim) - 1)] - t
        near = ((dprev >= 0) & (dprev < p.stim_excl_after_ms * fs / 1000)) | \
               ((dnext >= 0) & (dnext < p.stim_excl_before_ms * fs / 1000))
        ok &= ~near
    tt = t[ok]
    if len(tt) < p.min_clean_spikes:
        tt = t[edge]
    if len(tt) > p.n_waveforms:
        tt = np.sort(rng.choice(tt, p.n_waveforms, replace=False))
    return tt


def waveform_features(snip, pos, p, fs, shank=None):
    """Shape of the mean waveform (guide 3) from snippets (k, samples, channels).
    shank: shank of each channel, None for a linear probe (see channel_distance)."""
    mw = snip.mean(0)
    ptp = mw.max(0) - mw.min(0)
    pk = int(np.argmax(ptp))
    w = mw[:, pk]
    tr_i, pk_i = int(np.argmin(w)), int(np.argmax(w))
    trough, peak = float(w[tr_i]), float(w[pk_i])
    neg = abs(trough) >= peak
    main_i = tr_i if neg else pk_i
    t2p = (np.argmax(w[tr_i:]) if neg else np.argmin(w[pk_i:])) / fs * 1000
    sgn = -1 if neg else 1
    above = (sgn * w) > abs(w[main_i]) / 2
    lo = hi = main_i
    while lo > 0 and above[lo - 1]:
        lo -= 1
    while hi < len(w) - 1 and above[hi + 1]:
        hi += 1
    hw = (hi - lo + 1) / fs * 1000
    resid = snip[:, :, pk] - w[None]
    noise = 1.4826 * np.median(np.abs(resid[:, :10])) + 1e-9
    dist = channel_distance(pos, shank, pk)
    near = np.argsort(dist, kind='stable')[:7]
    near = near[dist[near] <= p.consistency_max_um]
    m = mw[:, near].ravel()
    ss = snip[:, :, near].reshape(len(snip), -1)
    with np.errstate(invalid='ignore', divide='ignore'):
        cons = float(np.median([np.corrcoef(m, s)[0, 1] for s in ss])) if len(ss) > 2 else np.nan
    fp_mask = (ptp > p.footprint_frac * ptp[pk]) & np.isfinite(dist)      # not other shanks
    e = w ** 2
    centre = e[p.pre - 8:p.pre + 20].sum() / (e.sum() + 1e-12)
    # sign changes among the samples above 25% of the largest |w|
    lobes, prev = 0, 0
    big = np.abs(w) > 0.25 * np.abs(w).max()
    for i in range(len(w)):
        if big[i] and np.sign(w[i]) != prev:
            lobes += 1
            prev = np.sign(w[i])
    return mw, dict(peak_ch=pk, peak_y=float(pos[pk, 1]), ptp_uv=float(ptp[pk]), trough_uv=trough, peak_uv=peak,
                    negative=bool(neg), t2p_ms=float(t2p), halfwidth_ms=float(hw), snr=float(ptp[pk] / noise),
                    consistency=cons, footprint_ch=int(fp_mask.sum()), span_um=float(np.ptp(pos[fp_mask, 1])),
                    centre_frac=float(centre), lobes=int(lobes), n_wf=len(snip))


# ----------------------------------------------------------------------------- stage 1

def unit_metrics(sort, p=None, progress=True, rng=None):
    """Per-unit metrics and mean waveforms. Returns (metrics DataFrame, dict for waveforms.npz)."""
    p = resolve_params(p, sort)
    rng = np.random.default_rng(0) if rng is None else rng
    dat = sort.memmap()
    fs, T, stim = sort.fs, sort.T, sort.stim
    pb = int(p.presence_bin_s * fs)
    rows, wfs, acgs, isih = [], [], [], []
    t0 = time.time()
    for k, c in enumerate(sort.cids):
        t = sort.times(c)
        n = len(t)
        d = np.diff(t)
        v15 = int((d < 1.5e-3 * fs).sum())
        v05 = int((d < 0.5e-3 * fs).sum())
        rpv = v15 / (2 * 1.5e-3 * fs * n * n / T) if n > 1 else np.nan
        g = acg_one_sided(t, fs, nmax=p.acg_max_spikes, rng=rng)
        ref, sh, exp_c = refractoriness(g)
        pk_ms, pk_ratio = acg_peak(g, p)
        o24, r24 = stim_lock(t, stim, fs, T, 2.0, 4.0)
        o410, r410 = stim_lock(t, stim, fs, T, 4.0, 10.0)
        snip = read_snippets(dat, waveform_spike_times(t, stim, T, p, fs, rng), sort.chmap, p, fs)
        if len(snip):
            mw, wf = waveform_features(snip, sort.pos, p, fs, None if sort.linear else sort.shank)
        else:
            mw, wf = np.zeros((p.pre + p.post, len(sort.chmap)), np.float32), dict(n_wf=0)
        pres = (np.histogram(t, np.arange(0, T + pb, pb))[0] > 0).mean()
        rows.append(dict(cluster_id=int(c), n_spikes=n, fr_hz=n / (T / fs), v15=v15, v05=v05, rpv_ratio=rpv,
                         presence=pres, stim_2_4_n=o24, stim_2_4_ratio=r24, stim_4_10_n=o410, stim_4_10_ratio=r410,
                         **wf, ks_amp_median=float(np.median(sort.amps[sort.index(c)])),
                         ref=ref, sh=sh, exp_c=exp_c, acg_peak_ms=pk_ms, acg_peak_ratio=pk_ratio,
                         isi_mode_ms=float((np.argmax(np.histogram(d / fs * 1000, np.arange(0, 100.5, 0.5))[0]) + 0.5) * 0.5) if n > 1 else np.nan))
        wfs.append(mw.astype(np.float32))
        acgs.append(g)
        isih.append(np.histogram(d / fs * 1000, bins=np.arange(0, 100.5, 0.5))[0])
        if progress and k % 25 == 0:
            print('  metrics %d/%d  %.0fs' % (k, len(sort.cids), time.time() - t0), flush=True)
    m = pd.DataFrame(rows)
    m = add_stim_latency(m, sort, p)
    if sort.ks_label is not None:
        m['KSLabel'] = m.cluster_id.map(sort.ks_label)
    cp = os.path.join(sort.ks_dir, 'cluster_ContamPct.tsv')
    if os.path.exists(cp):
        m['ContamPct'] = m.cluster_id.map(pd.read_csv(cp, sep='\t').set_index('cluster_id').ContamPct)
    W = dict(cids=sort.cids, wf=np.stack(wfs), acg=np.stack(acgs), isih=np.stack(isih), pos=sort.pos)
    return m, W


def add_stim_latency(m, sort, p):
    """Latency percentiles, pulses followed and polarity split for stim-locked units (guide 6.2)."""
    cols = dict(stim_lat_p10=np.nan, stim_lat_p50=np.nan, stim_lat_p90=np.nan, stim_pulse_frac=np.nan,
                stim_plus_frac=np.nan, stim_plus_pulses=np.nan)
    for k, v in cols.items():
        m[k] = v
    if len(sort.stim) == 0:
        return m
    plus_pulses = float(np.mean(sort.stim_pol == '+'))
    for i, r in m.iterrows():
        if r.stim_2_4_n < p.stim_min_spikes or (r.stim_2_4_ratio < p.stim_lock_ratio and
                                                 r.stim_2_4_n / max(r.n_spikes, 1) <= p.stim_frac_noise):
            continue
        lat, j, pol = stim_latencies(sort.times(r.cluster_id), sort.stim, sort.stim_pol, sort.fs)
        if len(lat) == 0:
            continue
        m.loc[i, ['stim_lat_p10', 'stim_lat_p50', 'stim_lat_p90']] = np.percentile(lat, [10, 50, 90])
        in24 = (lat >= 2) & (lat < 4)
        m.loc[i, 'stim_pulse_frac'] = len(np.unique(j[in24])) / len(sort.stim)
        m.loc[i, 'stim_plus_frac'] = float(np.mean(pol == '+'))
        m.loc[i, 'stim_plus_pulses'] = plus_pulses
    return m


# ----------------------------------------------------------------------------- stage 2

def _isi_class(ref, p):
    return 'bad' if ref > p.ref_bad else 'fair' if ref > p.ref_fair else 'ok'


def label_units(m, p=None):
    """Rule labels (guide 4.1) with section 6's review rules. Returns a DataFrame indexed by
    cluster_id with label, isi, reasons (list), review (list), note (str)."""
    p = p or Params()
    m = m.set_index('cluster_id') if 'cluster_id' in m else m
    site_um = p.um_per_site or LINEAR_PITCH_UM
    out = []
    for c, r in m.iterrows():
        isi = _isi_class(r.ref, p)
        reasons, review = [], []
        sf = r.stim_2_4_n / max(r.n_spikes, 1)
        huge = r.ptp_uv > p.noise_ptp_uv
        stim = sf > p.stim_frac_noise
        incons = not (r.consistency >= p.min_consistency)        # NaN counts as inconsistent
        positive = (not r.negative) and isi != 'ok'
        shape = r.lobes >= p.max_lobes or (r.centre_frac < p.min_centre_frac and isi == 'bad')
        if huge:
            reasons.append('huge amplitude artefact (%.0f uV)' % r.ptp_uv)
        if stim:
            reasons.append('%.0f%% of spikes 2-4 ms after stim' % (100 * sf))
        if incons:
            reasons.append('no consistent waveform (consistency %.2f)' % r.consistency)
        if positive:
            reasons.append('positive-going waveform, ISI %s (ACG ratio %s)' % (isi, _ratio(r.ref)))
        if shape:
            reasons.append('waveform not spike shaped (%d lobes, centre %.2f)' % (r.lobes, r.centre_frac))
        label = None
        only_positive = positive and not (huge or stim or incons or shape)
        if only_positive:
            rhythmic = (p.acg_peak_min_ms <= r.acg_peak_ms <= p.acg_peak_max_ms) and r.acg_peak_ratio >= p.acg_peak_ratio
            if r.ptp_uv > p.pos_mua_ptp_uv and r.footprint_ch * site_um <= p.pos_mua_max_footprint_um and rhythmic:
                label = 'mua'
                reasons = ['large positive-going spike (%.0f uV, %d ch), ACG peak at %.0f ms, ISI %s (ACG ratio %s)'
                           % (r.ptp_uv, r.footprint_ch, r.acg_peak_ms, isi, _ratio(r.ref))]
                review.append('positive-going: real unit with double detections, or artefact?')
            elif isi == 'fair' and r.consistency >= p.pos_small_min_consistency and r.lobes <= p.pos_small_max_lobes \
                    and r.centre_frac >= p.min_centre_frac:
                label = 'mua'
                reasons = ['clean positive-going spike (%.0f uV), partly refractory (ACG ratio %s)' % (r.ptp_uv, _ratio(r.ref))]
                review.append('small positive-going unit: mua or noise?')
        if label is None and reasons:
            label = 'noise'
            if p.shape_review and positive and not (huge or stim or incons) and r.halfwidth_ms <= p.narrow_max_halfwidth_ms:
                reasons.append('narrow (%.0f uV, halfwidth %.2f ms, %d ch)' % (r.ptp_uv, r.halfwidth_ms, r.footprint_ch))
                review.append('narrow positive-going spike: mua or noise?')
        if label is None:
            if r.exp_c < p.min_exp_c:
                label = 'unsure'
                reasons.append('too few spikes to judge ISI (n=%d)' % r.n_spikes)
                review.append('too few spikes%s' % (', but large and clean' if r.ptp_uv >= 2 * p.mua_ptp_uv and r.consistency >= 0.6 else ''))
            elif isi != 'ok' and r.ptp_uv >= p.mua_ptp_uv and bursts_ok(r, p):
                label = 'good'
                reasons.append('bursts: ACG ratio %s, but its rate at %g-%g ms is %.2f of its peak at %.1f ms (SNR %.1f)'
                               % (_ratio(r.ref), p.burst_lo_ms, p.burst_hi_ms, r.burst_dip, r.burst_peak_ms, r.snr))
                if r.burst_dip > p.burst_sure_dip:
                    review.append('bursty with a shallow dip: good or mua?')
            elif isi == 'bad':
                label = 'mua'
                reasons.append('no refractory period (ACG ratio %s)' % _ratio(r.ref))
            elif isi == 'fair':
                label = 'mua'
                reasons.append('partly refractory (ACG ratio %s)' % _ratio(r.ref))
            elif r.ptp_uv < p.mua_ptp_uv:
                label = 'mua'
                reasons.append('ISI ok but only %.0f uV' % r.ptp_uv)
            else:
                label = 'good'
                reasons.append('ACG ratio %s' % _ratio(r.ref))
        # stim-locked spikes: say what the latencies look like (artefact or evoked)
        if np.isfinite(r.get('stim_lat_p50', np.nan)) and r.stim_2_4_n >= p.stim_min_spikes:
            lat = 'latency %.1f/%.1f/%.1f ms (p10/50/90), %.0f%% of pulses, %.0f%% after + pulses (%.0f%% of pulses are +), y %.0f um' % (
                r.stim_lat_p10, r.stim_lat_p50, r.stim_lat_p90, 100 * r.stim_pulse_frac, 100 * r.stim_plus_frac,
                100 * r.stim_plus_pulses, r.peak_y)
            evoked = r.stim_lat_p50 >= p.evoked_min_latency_ms and (r.stim_lat_p90 - r.stim_lat_p10) <= p.evoked_max_jitter_ms
            if evoked:
                reasons.append('has stim-evoked spikes? ' + lat)
                review.append('stim-locked with a consistent latency: evoked or antidromic spike?')
            elif stim:
                reasons.append('looks like artefact at the blank edge: ' + lat)
                review.append('stim-locked: artefact or evoked?')
        if label == 'noise' and getattr(r, 'KSLabel', None) == 'good':
            review.append('Kilosort called it good')
        out.append(dict(cluster_id=c, label=label, isi=isi, reasons=reasons, review=review))
    L = pd.DataFrame(out).set_index('cluster_id')
    # refractory but odd (guide 6.4): a small, broad, shallow wave, or most intervals at 1-2 ms
    for c in L.index[(L.label == 'good')]:
        r = m.loc[c]
        if r.ptp_uv < p.shallow_max_ptp_uv and r.halfwidth_ms >= p.broad_min_halfwidth_ms and r.t2p_ms >= p.broad_min_t2p_ms:
            L.at[c, 'reasons'] = L.at[c, 'reasons'] + ['broad shallow wave (%.0f uV, halfwidth %.2f ms, trough-to-peak '
                                                       '%.2f ms)' % (r.ptp_uv, r.halfwidth_ms, r.t2p_ms)]
            L.at[c, 'review'] = L.at[c, 'review'] + ['refractory but broad shallow wave: good or unsure?']
    for c in L.index[(L.label == 'good')] if p.shape_review else []:
        r = m.loc[c]
        if r.centre_frac < p.slow_max_centre_frac and r.halfwidth_ms >= p.slow_min_halfwidth_ms:
            L.at[c, 'reasons'] = L.at[c, 'reasons'] + ['looks like a slow wave (%.0f%% of its energy around the spike, halfwidth %.2f ms, '
                                                       '%.0f uV)' % (100 * r.centre_frac, r.halfwidth_ms, r.ptp_uv)]
            L.at[c, 'review'] = ['slow wave: good or noise?'] + L.at[c, 'review']
    for c in L.index[(L.label == 'good')]:
        if m.at[c, 'isi_mode_ms'] < p.short_isi_mode_ms and not bursts_ok(m.loc[c], p):
            L.at[c, 'label'] = 'unsure'
            L.at[c, 'reasons'] = L.at[c, 'reasons'] + ['most intervals at %.1f ms' % m.at[c, 'isi_mode_ms']]
            L.at[c, 'review'] = L.at[c, 'review'] + ['burster or sorting error?']
    return L


# ----------------------------------------------------------------------------- stage 3

def wf_corr(a, b, ok=None, maxlag=4, frac=0.3):
    """Best correlation over +-maxlag samples on the channels where either waveform has
    ptp above frac of its maximum (optionally also within ok)."""
    pa, pb = np.ptp(a, 0), np.ptp(b, 0)
    sel = (pa > frac * pa.max()) | (pb > frac * pb.max())
    if ok is not None:
        sel &= ok
    ch = np.where(sel)[0]
    if len(ch) < 2:
        return -1.0
    n, best = len(a), -1.0
    with np.errstate(invalid='ignore', divide='ignore'):
        for L in range(-maxlag, maxlag + 1):
            x = a[max(0, L):n + min(0, L)][:, ch].ravel()
            y = b[max(0, -L):n + min(0, -L)][:, ch].ravel()
            r = np.corrcoef(x, y)[0, 1]
            if np.isfinite(r):
                best = max(best, r)
    return float(best)


class _Grid:
    """Waveforms of one shank on a full grid of probe rows (pitch_um) x columns, switched-off
    sites masked, for comparing a waveform with another shifted along the probe. A shift moves
    every column onto itself. by_column=False (linear probe): depth only, x is ignored."""

    def __init__(self, wf, pos, pitch, by_column=False):
        row = np.round((pos[:, 1] - pos[:, 1].min()) / pitch).astype(int)
        col = np.unique(np.round(pos[:, 0], 3), return_inverse=True)[1].ravel() if by_column else np.zeros(len(pos), int)
        self.ok = np.allclose(row * pitch + pos[:, 1].min(), pos[:, 1]) and len(set(zip(row, col))) == len(row)
        if not self.ok:
            return
        ng, nc = row.max() + 1, col.max() + 1
        self.W = np.zeros((len(wf), wf.shape[1], ng, nc), np.float32)
        self.W[:, :, row, col] = wf
        self.has = np.zeros((ng, nc), bool)
        self.has[row, col] = True

    def best_shift(self, i, j, rows):
        if not self.ok:
            return -1.0, 0
        best = (-1.0, 0)
        for s in range(-rows, rows + 1):
            B = np.roll(self.W[j], s, 1)
            ok = self.has & np.roll(self.has, s, 0)
            if s > 0:
                ok[:s] = False
            elif s < 0:
                ok[s:] = False
            r = wf_corr(self.W[i].reshape(len(B), -1), B.reshape(len(B), -1), ok.ravel())
            if r > best[0]:
                best = (r, s)
        return best


def _shank_lookup(sort, m):
    """(shank of a unit, mask of the channels on its shank or None when there is only one)."""
    if not sort.multi_shank:
        return (lambda c: 0), (lambda c: None)
    pk = m.peak_ch
    of = {int(c): int(sort.shank[int(v)]) if np.isfinite(v) else -int(c) - 1 for c, v in pk.items()}   # no waveform: alone
    return (lambda c: of[int(c)]), (lambda c: sort.shank == of[int(c)])


def merge_pairs(sort, m, W, p=None, rng=None):
    """First-pass merge candidates (guide 4.2) from similar_templates.npy."""
    p = p or Params()
    rng = np.random.default_rng(1) if rng is None else rng
    path = os.path.join(sort.ks_dir, 'similar_templates.npy')
    if not os.path.exists(path):
        return pd.DataFrame()
    sim = np.load(path)
    m = m.set_index('cluster_id') if 'cluster_id' in m else m
    ci = {int(c): i for i, c in enumerate(W['cids'])}
    fs, T = sort.fs, sort.T
    shank_of, on_shank = _shank_lookup(sort, m)
    edges = np.round(np.arange(-30, 30.5, 0.5) * fs / 1000).astype(np.int64)
    lag = (edges[:-1] + edges[1:]) / 2 / fs * 1000
    cen, sh = np.abs(lag) < 1.5, (np.abs(lag) > 10) & (np.abs(lag) < 30)
    tb = np.arange(0, T + 600 * fs, 600 * fs)
    rows, seen = [], set()
    for c in sort.cids:
        if c >= len(sim):
            continue
        for j in np.argsort(-sim[c])[1:p.sim_neighbours + 1]:
            if sim[c, j] < p.sim_min:
                break
            key = tuple(sorted((int(c), int(j))))
            if key in seen or key[0] not in ci or key[1] not in ci:
                continue
            seen.add(key)
            a, b = key
            if shank_of(a) != shank_of(b):
                continue
            dy = abs(m.at[a, 'peak_y'] - m.at[b, 'peak_y'])
            if dy > p.pair_max_dy:
                continue
            wc = wf_corr(W['wf'][ci[a]], W['wf'][ci[b]], on_shank(a))
            if wc < p.pair_min_wf:
                continue
            ta, tb_ = sort.times(a), sort.times(b)
            x, y, flip = (ta, tb_, False) if len(ta) <= len(tb_) else (tb_, ta, True)
            g = ccg_counts(_sub(x, 20000, rng), y, edges) * (len(x) / min(len(x), 20000))
            g = g[::-1] if flip else g
            tm = np.sort(np.r_[ta, tb_])
            n = len(tm)
            rpv_m = (np.diff(tm) < 1.5e-3 * fs).sum() / (2 * 1.5e-3 * fs * n * n / T)
            ha, hb = np.histogram(ta, tb)[0], np.histogram(tb_, tb)[0]
            tc = np.corrcoef(ha, hb)[0, 1] if ha.std() > 0 and hb.std() > 0 else np.nan
            row = dict(a=a, b=b, sim=float(sim[c, j]), wf_corr=wc, dy=dy, ptp_a=m.at[a, 'ptp_uv'], ptp_b=m.at[b, 'ptp_uv'],
                       n_a=len(ta), n_b=len(tb_), ccg_dip=g[cen].mean() / (g[sh].mean() + 1e-9), ccg_shoulder=g[sh].mean(),
                       rpv_a=m.at[a, 'rpv_ratio'], rpv_b=m.at[b, 'rpv_ratio'], rpv_merged=rpv_m, time_corr=tc,
                       ref_a=np.nan, ref_b=np.nan, ref_m=np.nan, exp_m=np.nan)
            if wc > p.pair_merged_acg_wf:
                row['ref_a'] = refractoriness(acg_one_sided(ta, fs, nmax=50000, rng=rng))[0]
                row['ref_b'] = refractoriness(acg_one_sided(tb_, fs, nmax=50000, rng=rng))[0]
                row['ref_m'], _, row['exp_m'] = refractoriness(acg_one_sided(tm, fs, nmax=50000, rng=rng))
            rows.append(row)
    return pd.DataFrame(rows)


def merge_test(sort, m, W, p=None, rng=None):
    """Drift-aware merge test (guide 4.3) plus the pair check of 4.4 for every pair on one shank."""
    p = resolve_params(p, sort)
    rng = np.random.default_rng(0) if rng is None else rng
    m = m.set_index('cluster_id') if 'cluster_id' in m else m
    fs, T = sort.fs, sort.T
    cids = [int(c) for c in W['cids']]
    ci = {c: i for i, c in enumerate(cids)}
    shank_of, on_shank = _shank_lookup(sort, m)
    grids = {}
    for s in np.unique(sort.shank):
        ch = np.flatnonzero(sort.shank == s)
        grids[int(s) if sort.multi_shank else 0] = _Grid(W['wf'][:, :, ch], sort.pos[ch], p.pitch_um, by_column=not sort.linear)
    shift_rows = int(p.m3_shift_um // p.pitch_um)
    MIN = int(60 * fs)
    nb = int(T // MIN) + 1
    H = {c: np.bincount((sort.times(c) // MIN).astype(int), minlength=nb)[:nb] for c in cids}
    e = np.round(np.arange(-50, 50.5, 0.5) * fs / 1000).astype(np.int64)
    lag = (e[:-1] + e[1:]) / 2 / fs * 1000
    acg = W['acg']
    sh = acg[:, 40:].mean(1)
    strip_bin = int(20 * 60 * fs)
    R = []
    for ia, a in enumerate(cids):
        for b in cids[ia + 1:]:
            if shank_of(a) != shank_of(b):
                continue
            dy = abs(m.at[a, 'peak_y'] - m.at[b, 'peak_y'])
            ta, tb = sort.times(a), sort.times(b)
            if dy > p.m3_max_dy or min(len(ta), len(tb)) < p.m3_min_spikes:
                continue
            r0 = wf_corr(W['wf'][ci[a]], W['wf'][ci[b]], on_shank(a))
            rs, s = grids[shank_of(a)].best_shift(ci[a], ci[b], shift_rows)
            if max(r0, rs) < p.m3_min_wf:
                continue
            ha, hb = H[a], H[b]
            s10 = lambda h: np.convolve(h, np.ones(10), 'valid')[::10]
            xa, xb = s10(ha), s10(hb)
            tc = np.corrcoef(xa, xb)[0, 1] if len(xa) > 1 and xa.std() > 0 and xb.std() > 0 else np.nan
            sup = (acg[ci[a]] < p.m3_supp_frac * sh[ci[a]]) & (acg[ci[b]] < p.m3_supp_frac * sh[ci[b]])
            sup[:3] = False
            k = 0
            while 3 + k < len(sup) and sup[3 + k]:
                k += 1
            hi = (3 + k) * 0.5
            act_a, act_b = ha >= p.m3_active_frac * np.percentile(ha, 95), hb >= p.m3_active_frac * np.percentile(hb, 95)
            both = act_a & act_b
            overlap = both.sum() / max(min(act_a.sum(), act_b.sum()), 1)
            x, y = [t[both[(t // MIN).astype(int)]] for t in (ta, tb)]
            if len(x) > len(y):
                x, y = y, x
            nx = len(x)
            x = _sub(x, p.ccg_max_spikes, rng)
            g = ccg_counts(x, y, e) if len(x) else np.zeros(len(e) - 1)
            w = (np.abs(lag) > 1.5) & (np.abs(lag) < hi)
            base = g[np.abs(lag) > 20].mean()
            exp = base * w.sum()
            dup, pref = pair_check(ta, tb, fs, p.ccg_max_spikes, rng)
            q5 = lambda t, q: float(np.percentile(t, q)) / fs
            R.append(dict(a=a, b=b, wc=r0, wcs=rs, shift=s, shift_um=s * p.pitch_um, dy=dy, pa=m.at[a, 'ptp_uv'], pb=m.at[b, 'ptp_uv'],
                          na=len(ta), nb=len(tb), tc=tc, both_min=int(both.sum()), overlap=overlap, hi=hi, exp=exp, obs=g[w].sum(),
                          score=g[w].sum() / exp if exp > 0 else np.nan, dup=dup, pair_ref=pref,
                          a_t05=q5(ta, 5), a_t95=q5(ta, 95), b_t05=q5(tb, 5), b_t95=q5(tb, 95),
                          act_a=activity_strip(ta, T, strip_bin), act_b=activity_strip(tb, T, strip_bin)))
    return pd.DataFrame(R)


def _when(sec):
    return '~%.1f h' % (sec / 3600) if sec >= 5400 else '~%.0f min' % (sec / 60)


def decide_pairs(R, L, m, p=None):
    """Guide 4.4's decision table applied to merge_test's pairs.

    Returns (actions: {cid: [str]}, notes: {cid: [str]}, relabel: {cid: (label, reason)}).
    """
    p = p or Params()
    m = m.set_index('cluster_id') if 'cluster_id' in m else m
    actions, notes, relabel = {}, {}, {}
    add = lambda d, c, s: d.setdefault(int(c), []).append(s)
    if R is None or len(R) == 0:
        return actions, notes, relabel
    # duplicates first, biggest overlap first, so a unit is only ever the duplicate of one other
    for r in R.sort_values('dup', ascending=False).itertuples():
        a, b = int(r.a), int(r.b)
        big, small = (a, b) if r.na >= r.nb else (b, a)
        if np.isfinite(r.dup) and r.dup >= p.dup_frac and small not in relabel and big not in relabel:
            add(actions, small, 'duplicate of %d' % big)
            relabel[small] = ('noise', '%.0f%% of spikes are second detections of spikes in %d: leave out, do not merge'
                              % (100 * r.dup, big))
    for r in R.itertuples():
        a, b = int(r.a), int(r.b)
        la, lb = L.at[a, 'label'], L.at[b, 'label']
        if 'noise' in (la, lb) or a in relabel or b in relabel:
            continue
        ia, ib = L.at[a, 'isi'], L.at[b, 'isi']
        wc = max(r.wc, r.wcs)
        where = '%.0f um apart' % r.dy + (', waveform matches after a %d um shift' % abs(r.shift_um) if r.wcs > r.wc and r.shift else '')
        if r.exp >= p.m3_min_exp:
            if r.score < p.m3_max_score:
                mua = [c for c, i in ((a, ia), (b, ib)) if i != 'ok']
                good = [c for c in (a, b) if L.at[c, 'label'] == 'good']
                if mua and good:
                    for c in (a, b):
                        add(notes, c, 'same shape as %d (r %.2f) and cross-refractory (score %.2f), but %d is not refractory: '
                                      'not suggested as a merge into a good unit' % (b if c == a else a, wc, r.score, mua[0]))
                    continue
                for c, o in ((a, b), (b, a)):
                    add(actions, c, 'merge %d' % o)
                    add(notes, c, 'fires with %d without spikes within %.1f ms of each other (score %.2f, CCG 0.5-1.5 ms %.2f of '
                                  'baseline), r %.2f, %s' % (o, r.hi, r.score, r.pair_ref, wc, where))
            elif wc >= p.different_note_wf:
                for c, o in ((a, b), (b, a)):
                    add(notes, c, 'same shape as %d (r %.2f) but they fire together without a refractory gap '
                                  '(score %.2f): do not merge' % (o, wc, r.score))
        elif np.isfinite(r.tc) and ((r.tc < p.handoff_tc and r.overlap <= p.handoff_max_overlap) or (r.tc <= p.handoff_strong_tc and r.overlap <= p.handoff_strong_max_overlap)):
            early, late = (a, b) if r.a_t05 + r.a_t95 <= r.b_t05 + r.b_t95 else (b, a)
            t_stop = r.a_t95 if early == a else r.b_t95
            amp_e, amp_l = m.at[early, 'ptp_uv'], m.at[late, 'ptp_uv']
            ratio = max(amp_e, amp_l) / max(min(amp_e, amp_l), 1e-9)
            few = [c for c in (a, b) if L.at[c, 'label'] == 'unsure']
            not_ref = [c for c, i in ((a, ia), (b, ib)) if i != 'ok']
            txt = '%d stops as %d starts (%s), r %.2f, %s' % (early, late, _when(t_stop), wc, where)
            if ratio <= p.handoff_amp_ratio and r.dy <= p.handoff_max_dy and not few and not not_ref:
                q, why = '', 'same amplitude (%.0f / %.0f uV): drift' % (amp_e, amp_l)
            else:
                q = '?'
                why = []
                if ratio > p.handoff_amp_ratio:
                    why.append('amplitude changes %.0f to %.0f uV' % (amp_e, amp_l))
                if r.dy > p.handoff_max_dy:
                    why.append('peak %.0f um apart' % r.dy)
                if few:
                    why.append('few spikes in %s' % ', '.join(map(str, few)))
                if not_ref:
                    why.append('%s only partly refractory' % ', '.join(map(str, not_ref)))
                why = '; '.join(why)
            for c, o in ((a, b), (b, a)):
                add(actions, c, 'merge%s %d' % (q, o))
                add(notes, c, txt + '; ' + why)
    # a unit with several merge partners: none of them is certain
    partners = {}
    for c, acts in actions.items():
        partners[c] = [int(x.split()[1]) for x in acts if x.startswith('merge')]
    for c, ps in partners.items():
        if len(ps) > 1:
            for o in ps:
                for u, v in ((c, o), (o, c)):
                    actions[u] = ['merge? %d' % v if x == 'merge %d' % v else x for x in actions[u]]
            add(notes, c, 'several merge candidates (%s): check which, if any' % ', '.join(map(str, ps)))
    return actions, notes, relabel


# ----------------------------------------------------------------------------- stage 4

def split_candidates(sort, p=None, rng=None, progress=True):
    """Guide 4.5: per unit with enough spikes, a 2-component GMM on a 5-PC projection of
    Kilosort's pc_features in runs of consecutive spikes, and how the sub-clusters relate."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    p = p or Params()
    rng = np.random.default_rng(2) if rng is None else rng
    path = os.path.join(sort.ks_dir, 'pc_features.npy')
    if not os.path.exists(path):
        return pd.DataFrame()
    pcf = np.load(path, mmap_mode='r')
    fs = sort.fs
    rows, t0 = [], time.time()
    for k, c in enumerate(sort.cids):
        ix = sort.index(c)
        n = len(ix)
        if n < p.split_min_spikes:
            continue
        L = p.split_run
        nrun = min(p.split_n_runs, n // L)
        st_ = np.linspace(0, n - L, nrun).astype(int)
        sel = np.unique(np.concatenate([np.arange(a, a + L) for a in st_]))
        gi = ix[sel]
        X = np.asarray(pcf[gi], dtype=np.float64).reshape(len(gi), -1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Z = PCA(5, random_state=0).fit_transform(X)
            Z /= Z[:, 0].std() + 1e-12
            try:
                gm = GaussianMixture(2, n_init=2, reg_covar=1e-3, random_state=0).fit(Z)
            except Exception:
                continue
        lab = gm.predict(Z)
        w = np.bincount(lab, minlength=2) / len(lab)
        if w.min() < 0.02:
            continue
        mu = [Z[lab == q].mean(0) for q in (0, 1)]
        Sw = sum(np.cov(Z[lab == q].T) for q in (0, 1)) + 1e-6 * np.eye(Z.shape[1])
        pr = Z @ np.linalg.solve(Sw, mu[1] - mu[0])
        a, b = pr[lab == 0], pr[lab == 1]
        d = abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
        h, be = np.histogram(pr, 50)
        h = np.convolve(h, np.ones(3) / 3, 'same')
        i, j = sorted(np.clip(np.searchsorted(be, [np.median(a), np.median(b)]) - 1, 0, 49))
        valley = h[i:j + 1].min() / max(min(h[i], h[j]), 1e-9) if j > i else 1.0
        T_ = sort.st[gi]
        run = np.searchsorted(st_, sel, 'right')
        cen = shd = 0.0
        for rr in np.unique(run):
            msk = run == rr
            x, y = T_[msk & (lab == 0)], T_[msk & (lab == 1)]
            if len(x) and len(y):
                q = _xacg(y, x, fs) + _xacg(x, y, fs)
                cen += q[:3].mean()
                shd += q[10:].mean()
        fr = np.array([(lab[run == rr] == 1).mean() for rr in np.unique(run)])
        amps = sort.amps[gi]
        rows.append(dict(cluster_id=int(c), n=n, dprime=d, w_min=w.min(), valley=valley, x_ref=cen / max(shd, 1e-9),
                         x_exp=3 * shd, frac_sd=fr.std(),
                         time_corr=np.corrcoef(np.arange(len(fr)), fr)[0, 1] if len(fr) > 2 and fr.std() > 0 else np.nan,
                         amp_ratio=np.median(amps[lab == 0]) / max(np.median(amps[lab == 1]), 1e-9)))
        if progress and k % 50 == 0:
            print('  splits %d/%d  %.0fs' % (k, len(sort.cids), time.time() - t0), flush=True)
    return pd.DataFrame(rows)


def _xacg(t, ref, fs):
    """One-sided cross-correlogram 0-50 ms of t around the spikes in ref."""
    edges = np.round(np.arange(0, 50.5, 0.5) * fs / 1000).astype(np.int64)
    g = ccg_counts(ref, t, edges)
    g[0] -= (np.searchsorted(t, ref, 'right') - np.searchsorted(t, ref)).sum()   # leave out lag 0
    return g


def flag_splits(S, L, m, p=None):
    """Units to mark 'split?' with a note. Returns {cid: note}."""
    p = p or Params()
    if S is None or len(S) == 0:
        return {}
    m = m.set_index('cluster_id') if 'cluster_id' in m else m
    x = S.set_index('cluster_id').join(m[['ptp_uv', 'footprint_ch']]).join(L[['label']])
    sel = x[(x.valley < p.split_valley) & (x.dprime > p.split_dprime) & (x.x_ref > p.split_x_ref) &
            (x.x_exp >= p.split_x_exp) & (x.frac_sd < p.split_frac_sd) & (x.ptp_uv > p.split_min_ptp) &
            (x.footprint_ch * (p.um_per_site or LINEAR_PITCH_UM) <= p.split_max_footprint_um) & (x.label != 'noise')]
    out = {}
    for c, r in sel.iterrows():
        if np.isfinite(r.time_corr) and abs(r.time_corr) > p.split_drift_tc:
            out[int(c)] = ('sub-clusters differ mostly over time (time corr %.2f, amplitude ratio %.2f): slow amplitude '
                           'change, may be one neuron; low priority' % (r.time_corr, r.amp_ratio))
        else:
            out[int(c)] = ('two sub-clusters in PC space (d\' %.1f, valley %.2f, smaller %.0f%%) that are not mutually '
                           'refractory (%.2f), amplitude ratio %.2f' % (r.dprime, r.valley, 100 * r.w_min, r.x_ref, r.amp_ratio))
    return out


# ----------------------------------------------------------------------------- assembling and writing

def assemble(L, m, actions, pair_notes, relabel, split_notes):
    """Final label / action / note / review per cluster."""
    out = L.copy()
    out['reasons'] = out.reasons.apply(list)
    out['review'] = out.review.apply(list)
    for c, (lab, why) in relabel.items():
        out.at[c, 'label'] = lab
        out.at[c, 'reasons'] = [why]
        out.at[c, 'review'] = []           # a duplicate is settled: nothing left to look at
    for c, ns in pair_notes.items():
        out.at[c, 'reasons'] = out.at[c, 'reasons'] + ns
    m = m.set_index('cluster_id') if 'cluster_id' in m else m
    if 'shank' in m:                       # several shanks: say where the unit is
        for c in out.index:
            out.at[c, 'reasons'] = out.at[c, 'reasons'] + ['shank %d, y %.0f um' % (m.at[c, 'shank'], m.at[c, 'peak_y'])]
    act = {c: list(v) for c, v in actions.items()}
    for c, n in split_notes.items():
        act.setdefault(c, []).append('split?')
        out.at[c, 'reasons'] = out.at[c, 'reasons'] + [n]
    for c, v in act.items():
        if any(s.startswith('merge?') for s in v):
            out.at[c, 'review'] = out.at[c, 'review'] + ['merge? needs a decision']
    uniq = lambda v: list(dict.fromkeys(v))        # a pair can repeat a reason (e.g. "57 only partly refractory")
    out['reasons'] = out.reasons.apply(uniq)
    out['review'] = out.review.apply(uniq)
    out['action'] = [', '.join(act.get(c, [])) for c in out.index]
    out['note'] = ['; '.join(r + (['REVIEW: ' + ', '.join(v)] if v else [])) for r, v in zip(out.reasons, out.review)]
    out['review_flag'] = out.review.apply(bool)
    for col in ('KSLabel', 'n_spikes', 'ptp_uv', 'shank', 'peak_y', 'ref', 'footprint_ch'):
        if col in m:
            out[col] = m[col]
    return out


def write_phy_columns(ks_dir, labels, overwrite=False, backup_dir=None):
    """Write cluster_claude_{label,action,note}.tsv. Existing files raise FileExistsError
    unless overwrite, which moves them into backup_dir (default claude_qc/old_<timestamp>)."""
    present = set(np.unique(np.load(os.path.join(ks_dir, 'spike_clusters.npy'))).astype(int))
    if present != set(int(c) for c in labels.index):
        raise ValueError('labels do not cover exactly the clusters in spike_clusters.npy')
    paths = {col: os.path.join(ks_dir, 'cluster_claude_%s.tsv' % col) for col in ('label', 'action', 'note')}
    existing = [f for f in paths.values() if os.path.exists(f)]
    if existing and not overwrite:
        raise FileExistsError('already there (use overwrite=True / --overwrite to replace, old ones are kept): %s'
                              % ', '.join(existing))
    if existing:
        backup_dir = backup_dir or os.path.join(ks_dir, 'claude_qc', 'old_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(backup_dir, exist_ok=True)
        for f in existing:
            shutil.move(f, os.path.join(backup_dir, os.path.basename(f)))
    srt = labels.sort_index()
    for col, f in paths.items():
        pd.DataFrame({'cluster_id': srt.index, 'claude_' + col: srt[col].values}).to_csv(f, sep='\t', index=False)
    return paths


def contact_sheet(png, ids, W, m, title=None, ncol=4, labels=None, shank=None):
    """Waveform on the 12 nearest channels (peak in red; shank: as in waveform_features), ISI 0-20 ms (<1.5 ms in red), ACG 0-50 ms."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids = list(ids)
    if not ids:
        return None
    m = m.set_index('cluster_id') if 'cluster_id' in m else m
    ci = {int(c): i for i, c in enumerate(W['cids'])}
    pos = W['pos']
    nrow = int(np.ceil(len(ids) / ncol))
    fig, axs = plt.subplots(nrow, ncol * 3, figsize=(ncol * 7, nrow * 2.6 + 0.4),
                            gridspec_kw=dict(width_ratios=[1.3, 1, 1] * ncol), squeeze=False)
    ns = W['wf'].shape[1]
    for k, c in enumerate(ids):
        r, q = divmod(k, ncol)
        a0, a1, a2 = axs[r, q * 3:q * 3 + 3]
        i, row = ci[int(c)], m.loc[c]
        wf = W['wf'][i]
        pk = int(row.peak_ch)
        dist = channel_distance(pos, shank, pk)
        near = np.argsort(dist, kind='stable')[:12]
        near = near[np.isfinite(dist[near])]
        near = near[np.lexsort((pos[near, 0], pos[near, 1]))]
        sc = max(np.ptp(wf[:, pk]), 1)
        for j, ch in enumerate(near):
            a0.plot(np.arange(ns) / 30 - 1, wf[:, ch] / sc * 1.5 + j, 'r' if ch == pk else 'k', lw=0.8)
        a0.set_yticks([])
        a0.set_xticks([])
        lab = labels.get(c, '') if labels is not None else ''
        where = 'sh%d y=%.0f' % (row.shank, row.peak_y) if 'shank' in row else 'y=%.0f' % row.peak_y
        a0.set_title('%d %s  %.0fuV  %s  fp=%d' % (c, lab, row.ptp_uv, where, row.footprint_ch), fontsize=8,
                     fontweight='bold', color=LABEL_COLOURS.get(lab, 'k'))
        h = W['isih'][i][:40]
        a1.bar(np.arange(40) * 0.5, h, width=0.5, align='edge', color=['r'] * 3 + ['0.4'] * 37)
        a1.set_title('ISI  rpv %s  n %d' % (_ratio(row.rpv_ratio), row.n_spikes), fontsize=8)
        a1.tick_params(labelsize=6)
        g = W['acg'][i]
        a2.bar(np.arange(len(g)) * 0.5, g, width=0.5, align='edge', color='0.3')
        a2.set_title('ACG %s  snr %.1f  cons %.2f' % (_ratio(row.ref), row.snr, row.consistency), fontsize=8)
        a2.tick_params(labelsize=6)
    for ax in axs.ravel()[len(ids) * 3:]:
        ax.axis('off')
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(png, dpi=70)
    plt.close(fig)
    return png


_FMT = {'ptp_uv': '%.0f', 'peak_y': '%.0f', 'n_spikes': '%d', 'footprint_ch': '%d'}
_HEAD = {'cluster_id': 'unit', 'KSLabel': 'Kilosort', 'n_spikes': 'spikes', 'ptp_uv': 'µV', 'peak_y': 'depth µm',
         'label': 'suggested', 'action': 'action', 'note': 'why'}


def _cell(col, v):
    if col in ('label', 'KSLabel') and v in LABEL_COLOURS:
        return '<span class="b %s">%s</span>' % (v, v)
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return ''
        return _FMT.get(col, '%d' if float(v).is_integer() else '%.2f') % v
    if col == 'note':
        t = html.escape(str(v))
        return t.replace('REVIEW:', '<b class="rv">REVIEW:</b>')
    return html.escape(str(v))


def _table(df, cols=None, index=True):
    """Small HTML table: label badges, sensible number formats, REVIEW highlighted."""
    if index:
        df = df.reset_index()
    cols = [c for c in (cols if cols is not None else df.columns) if c in df]
    if index and df.columns[0] not in cols:
        cols = [df.columns[0]] + cols
    head = ''.join('<th>%s</th>' % html.escape(_HEAD.get(str(c), str(c))) for c in cols)
    rows = ''.join('<tr>%s</tr>' % ''.join('<td class="c_%s">%s</td>' % (c, _cell(c, r[c])) for c in cols)
                   for _, r in df.iterrows())
    return '<table class="t"><tr>%s</tr>%s</table>' % (head, rows)


_CSS = """
body{font:14px/1.45 system-ui,-apple-system,'Segoe UI',sans-serif;margin:0;color:#1f2328;background:#fff}
main{max-width:1400px;margin:0 auto;padding:20px 28px 60px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:34px 0 8px;padding-top:8px;border-top:1px solid #d0d7de}
h3{font-size:14px;margin:20px 0 6px} h2,h3{scroll-margin-top:48px} .sub{color:#59636e;margin:0} .sub code{font-size:12px}
nav{position:sticky;top:0;background:#f6f8fa;border-bottom:1px solid #d0d7de;padding:8px 28px;z-index:1}
nav a{margin-right:16px;color:#0969da;text-decoration:none} nav a:hover{text-decoration:underline}
.status{display:inline-block;margin-top:10px;padding:6px 10px;border-radius:6px;background:#ddf4ff;border:1px solid #54aeff}
.status.dry{background:#fff8c5;border-color:#d4a72c}
.tiles{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0}
.tile{border:1px solid #d0d7de;border-radius:8px;padding:10px 16px;min-width:110px}
.tile .n{font-size:24px;font-weight:600} .tile .k{color:#59636e;font-size:12px}
.t{border-collapse:collapse;font-size:13px;margin:4px 0}
.t th{background:#f6f8fa;text-align:left;padding:4px 8px;border-bottom:1px solid #d0d7de;white-space:nowrap}
.t td{padding:4px 8px;border-bottom:1px solid #eaeef2;vertical-align:top}
.t tr:hover td{background:#f6f8fa} .c_note{max-width:780px} .c_action{white-space:nowrap} .c_cluster_id,.c_unit{font-weight:600}
.b{display:inline-block;padding:0 7px;border-radius:10px;font-size:12px;color:#fff}
.b.good{background:#1a7f37}.b.mua{background:#9a6700}.b.noise{background:#6e7781}.b.unsure{background:#0969da}
.c_KSLabel .b{background:#fff;color:#59636e;border:1px solid #d0d7de}
.rv{color:#cf222e} .q{color:#59636e;margin:2px 0 6px}
ol li{margin:3px 0} details{margin-top:6px} summary{cursor:pointer;color:#0969da}
img{max-width:100%;border:1px solid #d0d7de;border-radius:4px}
.side{display:flex;gap:40px;flex-wrap:wrap;align-items:flex-start}
"""


def write_report(out_dir, res, p, sheets):
    lab = res['labels']
    n = lab.label.value_counts().reindex(LABELS).fillna(0).astype(int)
    act = lab[lab.action != '']
    rev = lab[lab.review_flag].copy()
    rev['queue'] = rev.review.apply(lambda v: v[0])
    phy = res.get('phy_status', '')
    nav = [('summary', 'Summary'), ('howto', 'How to use'), ('actions', 'Actions (%d)' % len(act)),
           ('review', 'Review queue (%d)' % len(rev)), ('sheets', 'Contact sheets'), ('compare', 'Comparisons'),
           ('params', 'Parameters')]
    P = ['<nav>%s</nav><main>' % ''.join('<a href="#%s">%s</a>' % a for a in nav)]
    P.append('<h1>Auto-curation suggestions</h1><p class="sub"><code>%s</code> &middot; %s &middot; %d units</p>'
             % (html.escape(res['ks_dir']), datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), len(lab)))
    if phy:
        P.append('<div class="status%s">%s</div>' % ('' if res.get('phy_written') else ' dry', html.escape(phy)))
    tiles = [(n[k], k, LABEL_COLOURS[k]) for k in LABELS] + [(len(act), 'actions', '#1f2328'), (len(rev), 'to review', '#cf222e')]
    P.append('<h2 id="summary">Summary</h2><div class="tiles">%s</div>' % ''.join(
        '<div class="tile"><div class="n" style="color:%s">%d</div><div class="k">%s</div></div>' % (c, v, k) for v, k, c in tiles))
    if res.get('ids', 'clusters') == 'clusters':
        step2 = ('<li>In phy the cluster view gets three columns: <b>claude_label</b> (good / mua / noise / unsure), '
                 '<b>claude_action</b> (<i>merge N</i>, <i>merge? N</i>, <i>duplicate of N</i>, <i>split?</i>) and '
                 '<b>claude_note</b> (why). Sort on them, or filter, e.g. <code>claude_label == \'unsure\'</code>. '
                 'With the ClaudeCurationPlugin (phy_plugins/claude_curation.py): <b>ctrl+shift+n</b> steps through the '
                 'review queue, <b>ctrl+shift+a</b> / <b>ctrl+shift+g</b> accept a label / merge, and Claude &gt; '
                 '"Accept all confident labels" labels the rest in one go.</li>')
    else:
        step2 = ("<li>This run labels Kilosort's original clusters, so the unit numbers are template ids, not the cluster "
                 'ids phy shows now, and no phy columns were written. Everything is also in <code>labels.csv</code>.</li>')
    P.append('''<h2 id="howto">How to use this</h2><ol>
<li>These are suggestions only. Nothing has been merged, split or labelled in phy; <code>cluster_group.tsv</code> is untouched.</li>
%s
<li>Start with the <a href="#review">review queue</a>: the units where a person should decide, grouped by the question to answer.
 Their notes end with <b class="rv">REVIEW</b> and the question.</li>
<li>Then the <a href="#actions">actions</a>: <i>merge</i> = confident, <i>merge?</i> = check the pair, <i>duplicate of N</i> =
 leave this one out (do not merge).</li>
<li>Everything else can usually take its suggested label. The <a href="#sheets">contact sheets</a> are a quick visual check.</li>
</ol>''' % step2)
    P.append('<h2 id="actions">Actions (%d)</h2>' % len(act))
    P.append(_table(act, ['label', 'action', 'note']) if len(act) else '<p>No merges, duplicates or splits suggested.</p>')
    P.append('<h2 id="review">Review queue (%d)</h2>' % len(rev))
    if not len(rev):
        P.append('<p>Nothing needs a decision.</p>')
    for q, d in sorted(rev.groupby('queue'), key=lambda x: (-len(x[1]), x[0])):
        P.append('<h3>%s <span class="sub">(%d)</span></h3>' % (html.escape(q), len(d)) +
                 _table(d, ['label', 'KSLabel', 'n_spikes', 'ptp_uv', 'shank', 'peak_y', 'action', 'note']))
    P.append('<h2 id="sheets">Contact sheets</h2><p class="q">Per unit: waveform on the 12 nearest channels (peak channel red, title '
             'coloured by suggested label; fp = channels in the footprint), ISI histogram 0&ndash;20 ms (red: under 1.5 ms), '
             'ACG 0&ndash;50 ms with its ratio (refractory under %g, none over %g). Click a sheet for full size.</p>' % (p.ref_fair, p.ref_bad))
    if not any(s and s.get('file') for s in sheets.values()):
        P.append('<p>No contact sheets for this run (made with --no-sheets / sheets=False).</p>')
    for name, s in sheets.items():
        if s and s.get('file'):
            more = ' &middot; first %d of %d' % (s['shown'], s['total']) if s['shown'] < s['total'] else ''
            P.append('<h3>%s <span class="sub">(%d%s)</span></h3><a href="%s"><img src="%s"></a>' % (
                html.escape(name), s['shown'], more, os.path.basename(s['file']), os.path.basename(s['file'])))
    P.append('<h2 id="compare">Comparisons</h2><div class="side">')
    if 'KSLabel' in lab:
        ct = pd.crosstab(lab.label, lab.KSLabel.fillna('-'), margins=True, margins_name='total')
        P.append('<div><h3>Suggested (rows) vs Kilosort (columns)</h3>%s</div>' % _table(ct.rename_axis('suggested')))
    if 'claude_vs_previous' in res:
        P.append('<div><h3>New (rows) vs existing claude_label (columns)</h3>%s</div>'
                 % _table(res['claude_vs_previous'].rename_axis('new')))
    g = lab[lab.label == 'good']
    if len(g) and 'peak_y' in g:
        top = int(np.ceil(max(g.peak_y.max(), 1) / 250 + 1e-9)) * 250
        bands = pd.cut(g.peak_y, np.arange(0, top + 250, 250), right=False).value_counts().sort_index()
        bands.index = ['%d&ndash;%d' % (iv.left, iv.right) for iv in bands.index]
        bands = bands.to_frame('good units').rename_axis('depth µm (from tip)')
        P.append('<div><h3>Good units by depth</h3>%s</div>' % _table(bands).replace('&amp;ndash;', '&ndash;'))
    if 'shank' in lab:
        P.append('<div><h3>Suggested label by shank</h3><p class="q">Shanks are numbered as in Kilosort, from 1 '
                 '(SpikeGLX counts from 0).</p>%s</div>' % _table(pd.crosstab(lab.shank, lab.label).rename_axis('shank')))
    P.append('</div>')
    prm = pd.Series({k: ('%g' % v if isinstance(v, float) else v) for k, v in asdict(p).items()}).to_frame('value')
    P.append('<h2 id="params">Parameters</h2><details><summary>%d thresholds used for this run</summary>%s</details>'
             % (len(prm), _table(prm.rename_axis('name'))))
    P.append('</main>')
    path = os.path.join(out_dir, 'report.html')
    with open(path, 'w', encoding='utf8') as f:
        f.write('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                '<title>Auto-curation &middot; %s</title><style>%s</style>%s</html>'
                % (html.escape(os.path.basename(os.path.normpath(res['ks_dir']))), _CSS, '\n'.join(P)))
    return path


def auto_curate(ks_dir, out_dir=None, params=None, write_phy=True, overwrite=False, reuse_metrics=False,
                sheets=True, ids='clusters', progress=True):
    """Run every stage on a Kilosort output folder. Returns a dict of DataFrames
    (metrics, labels, merge_pairs, merge3, splits) and the paths written."""
    log = (lambda *a: print(*a, flush=True)) if progress else (lambda *a: None)
    sort = Sort(ks_dir, ids=ids)
    p = resolve_params(params, sort)
    if write_phy and (ids != 'clusters' or sort.curated):
        raise ValueError('phy columns can only be written for an uncurated sort with ids="clusters"')
    if write_phy and not overwrite:          # fail now, not after minutes of work
        there = [f for f in ('cluster_claude_%s.tsv' % c for c in ('label', 'action', 'note'))
                 if os.path.exists(os.path.join(ks_dir, f))]
        if there:
            raise FileExistsError('%s already has %s: pass overwrite=True / --overwrite to replace them '
                                  '(the old ones are kept in claude_qc/old_<time>/), or dry run' % (ks_dir, ', '.join(there)))
    out_dir = out_dir or os.path.join(ks_dir, 'claude_qc' if ids == 'clusters' else 'claude_qc_templates')
    os.makedirs(out_dir, exist_ok=True)
    log('%s: %d clusters, %d spikes, %d stim pulses' % (ks_dir, len(sort.cids), len(sort.st), len(sort.stim)))
    log('%.4g uV per count; %s' % (p.gain_uv, 'linear probe' if sort.linear else '%d shank(s), rows %g um apart, %g um of shank '
                                   'per site' % (len(np.unique(sort.shank)), p.pitch_um, p.um_per_site)))
    mpath, wpath = os.path.join(out_dir, 'metrics.csv'), os.path.join(out_dir, 'waveforms.npz')
    if reuse_metrics and os.path.exists(mpath) and os.path.exists(wpath):
        m = pd.read_csv(mpath)
        W = dict(np.load(wpath, allow_pickle=False))
        if set(m.cluster_id) != set(sort.cids):
            raise ValueError('%s is from a different set of clusters; rerun without reuse_metrics' % mpath)
        log('reusing %s' % mpath)
    else:
        log('stage 1: metrics and waveforms')
        m, W = unit_metrics(sort, p, progress)
        m.to_csv(mpath, index=False)
        np.savez(wpath, **W)
    log('stage 2: labels')
    m = add_burst(add_shank(add_acg_features(m, W, p), sort), sort, p)
    L = label_units(m, p)
    log('stage 3: merges')
    MP = merge_pairs(sort, m, W, p)
    MP.to_csv(os.path.join(out_dir, 'merge_pairs.csv'), index=False)
    R = merge_test(sort, m, W, p)
    R.to_csv(os.path.join(out_dir, 'merge3.csv'), index=False)
    actions, pnotes, relabel = decide_pairs(R, L, m, p)
    log('stage 4: splits')
    S = split_candidates(sort, p, progress=progress)
    S.to_csv(os.path.join(out_dir, 'splits.csv'), index=False)
    lab = assemble(L, m, actions, pnotes, relabel, flag_splits(S, L, m, p))
    lab.drop(columns=['reasons', 'review']).assign(review=lab.review.apply('; '.join)).to_csv(os.path.join(out_dir, 'labels.csv'))
    res = dict(ks_dir=ks_dir, out_dir=out_dir, ids=ids, metrics=m, labels=lab, merge_pairs=MP, merge3=R, splits=S)
    prev = os.path.join(ks_dir, 'cluster_claude_label.tsv')
    if ids == 'clusters' and os.path.exists(prev):     # template ids are not phy's cluster ids
        old = pd.read_csv(prev, sep='\t').set_index('cluster_id').claude_label
        res['claude_vs_previous'] = pd.crosstab(lab.label.rename('new'), old.reindex(lab.index).fillna('-').rename('previous'), margins=True, margins_name='total')
    sh = {}
    if sheets:
        log('contact sheets')
        mi = m.set_index('cluster_id')
        labs = lab.label.to_dict()

        def sheet(name, fname, ids, cap):
            ids = list(ids)
            sh[name] = dict(file=contact_sheet(os.path.join(out_dir, fname), ids[:cap], W, mi, labels=labs,
                                               shank=None if sort.linear else sort.shank),
                            shown=min(len(ids), cap), total=len(ids))
        rq = lab[lab.review_flag]
        rq = rq.assign(q=rq.review.str[0]).reset_index()
        rq['qn'] = rq.groupby('q').cluster_id.transform('size')
        sheet('Review queue (same order as the tables above)', 'sheet_review.png',
              rq.sort_values(['qn', 'q', 'cluster_id'], ascending=[False, True, True]).cluster_id, 48)
        misc = set(lab.index[lab.action.str.contains('split', regex=False)])
        if 'KSLabel' in lab:
            misc |= set(lab.index[(lab.KSLabel == 'mua') & (lab.label == 'good')])
        sheet('Split candidates and Kilosort mua called good', 'sheet_misc.png', sorted(misc), 32)
        g = lab[lab.label == 'good']
        sheet('Good (random sample)', 'sheet_good.png', sorted(g.sample(min(36, len(g)), random_state=3).index), 36)
        sheet('Noise', 'sheet_noise.png', lab.index[lab.label == 'noise'], 48)
    if write_phy:
        res['phy_columns'] = write_phy_columns(ks_dir, lab, overwrite=overwrite)
        log('wrote ' + ', '.join(res['phy_columns'].values()))
        res['phy_status'] = 'phy columns written: cluster_claude_label / action / note.tsv in this folder'
    elif ids == 'clusters':
        res['phy_status'] = 'Dry run: phy columns not written (run without --dry-run to write them)'
    else:
        res['phy_status'] = ("Run on Kilosort's original clusters (the sort is curated in phy): report only, "
                             'no phy columns; unit numbers are template ids')
    res['phy_written'] = bool(write_phy)
    res['report'] = write_report(out_dir, res, p, sh)
    log('counts: %s' % lab.label.value_counts().to_dict())
    log('review queue: %d units' % lab.review_flag.sum())
    log('report: %s' % res['report'])
    return res
