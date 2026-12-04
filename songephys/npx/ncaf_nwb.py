"""NCAF closed-loop (live spike detection + feedback) tables, linked to the recorded data.

NCAF runs on the live SpikeGLX stream, so its logs give absolute (acquisition)
sample counts. These map onto the recording through the per-trigger raw file
table; events that fell between saved trigger files are kept with NaN times
and recorded=False.

A run can hold several NCAF sessions (one subfolder of ncaf_outs each, e.g.
different counting windows). Each session is parsed on its own (its own
counting window, filter and target unit) and the results are combined, with
an `ncaf_session` column on every row and one row per session in
intervals/ncaf_sessions.

Links are DynamicTableRegions, one direction only (HDMF cannot read cycles):

    online_spike_events.trial         -> intervals/ncaf_trials
    online_spike_events.matched_unit  -> units
    ncaf_trials.syllable              -> intervals/syllables
    ncaf_trials.feedback_event        -> processing/ncaf/feedback_events
    feedback_events.ttl_event         -> acquisition/ttl_events (feedback line)
    syllable_times.syllable           -> intervals/syllables
    target_unit_candidates.unit       -> units

Optional links are ragged: each row holds 0 or 1 target rows. Read them with
table.to_dataframe(index=True), where an empty list means no link.
"""
import json

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO
from pynwb.epoch import TimeIntervals
from hdmf.common import DynamicTable
from scipy.ndimage import uniform_filter1d

from ..pipeline.targets import NWBIntervalsTarget, NWBProcessingTarget
from ..utils import pulse_edges
from . import ncaf
from .nwb import (NPXSessionTask, AddNIAcquisitionNWB, AddSyllablesNWB, AddNPXUnits,
                  make_table, optional_link, nearest)
from .spikeglx import memmap_bin, ni_volts_per_bit, sample_rate


def detect_feedback_bursts(x_volts, fs, threshold_v=0.02, smooth_samples=100, min_ms=5.0):
    """Noise bursts on the feedback-copy channel: onset, offset (samples) and mean dB.

    Bursts are found on a moving-average envelope of |x| (as snakeSort's
    get_feedbacks); onset/offset are then refined to the first/last raw sample
    above threshold so the envelope's smoothing does not shift them."""
    ax = np.abs(x_volts)
    env = uniform_filter1d(ax, size=smooth_samples, mode='nearest')
    r, f = pulse_edges(env >= threshold_v, invert=False)
    r, f = r + 1, f + 1
    keep = (f - r) >= min_ms * fs / 1000
    r, f = r[keep], f[keep]
    half = smooth_samples
    on, off, vol = [], [], []
    for a, b in zip(r, f):
        lo, hi = max(a - half, 0), min(b + half, len(ax))
        above = np.flatnonzero(ax[lo:hi] >= threshold_v)
        a2, b2 = (lo + above[0], lo + above[-1] + 1) if len(above) else (a, b)
        on.append(a2); off.append(b2)
        vol.append(np.mean(10 * np.log10(np.maximum(ax[a2:b2], np.finfo(np.float32).eps))))
    return np.array(on, dtype=np.int64), np.array(off, dtype=np.int64), np.array(vol)


def score_target_units(units_df, electrodes_df, online_t, filter_channels, window_s, max_dist_um, n):
    """Rank offline units by how well they explain the online-detected spikes.

    score = (frac - chance) / (1 - chance), where frac is the fraction of online
    spikes with a spike of the unit within +-window_s and chance = 1 - exp(-rate * 2 * window_s).
    Returns the top n rows and the row index (into units) of the selected unit:
    the best-scoring unit within max_dist_um of the filter channels, or the best
    score overall when the filter channels are unknown."""
    known = len(filter_channels) > 0
    if known:
        fx = electrodes_df.loc[filter_channels, 'rel_x'].mean()
        fy = electrodes_df.loc[filter_channels, 'rel_y'].mean()
    rows = []
    for row_i, (uid, u) in enumerate(units_df.iterrows()):
        x = u.spike_times
        if len(x) == 0 or len(online_t) == 0:
            continue
        j = nearest(x, online_t, window_s)
        frac = np.mean(j >= 0)
        chance = 1 - np.exp(-u.firing_rate * 2 * window_s)
        lag = (x[j[j >= 0]] - online_t[j >= 0]) * 1e3
        rows.append(dict(unit_row=row_i, kilosort_id=int(u.kilosort_id), group=str(u.group),
                         score=(frac - chance) / (1 - chance), match_frac=frac, chance=chance,
                         dist_um=float(np.hypot(u.ks_x - fx, u.ks_y - fy)) if known else np.nan,
                         median_lag_ms=float(np.median(lag)) if len(lag) else np.nan))
    rows.sort(key=lambda r: -r['score'])
    near = [r for r in rows if r['dist_um'] <= max_dist_um] if known else rows
    selected = near[0]['unit_row'] if near else -1
    return rows[:n], selected


def _fill_window(dec):
    """The counting window is only logged on TRIGGER lines; it is constant within a session."""
    for c in ('window_start_ms', 'window_end_ms'):
        logged = dec[c].dropna()
        dec[c] = dec[c].fillna(logged.mode().iloc[0] if len(logged) else np.nan)
    return dec


class AddNCAFNWB(NPXSessionTask):
    """NCAF sessions, trials, feedback events, online spikes and target-unit matching."""

    def requires(self):
        kw = dict(config=self.config, session=self.session)
        return [AddNIAcquisitionNWB(**kw), AddSyllablesNWB(**kw), AddNPXUnits(**kw)]

    def output(self):
        return {'intervals': NWBIntervalsTarget(self.nwb_path, 'ncaf_trials', 'ncaf_sessions'),
                'processing': NWBProcessingTarget(self.nwb_path, 'ncaf', 'online_spike_events',
                                                  'feedback_events', 'target_unit_candidates')}

    def run(self):
        cfg = self.cfg
        p = cfg['ncaf']
        root = cfg.ncaf_dir(self.session)
        clock = self.clock()
        ifs = clock.imec_fs
        tol = p['link_tol_ms'] / 1000
        pre, post = [x * ifs / 1000 for x in p['trial_window_ms']]

        # ---- read every NCAF session ----------------------------------------------
        sessions = []
        for si, (label, d) in enumerate(ncaf.find_sessions(root)):
            dec = _fill_window(ncaf.parse_decisions_log(d / 'decisions.log'))
            dec['ncaf_session'] = label
            st = np.sort(ncaf.read_spike_times(d / 'spikeTimes.txt'))
            syl = ncaf.read_syllable_times(d / 'syllableTimes.txt')
            syl['ncaf_session'] = label
            fdir = d / 'filters'
            filters = ncaf.read_filters(fdir) if fdir.exists() else []
            sessions.append(dict(label=label, dir=d, dec=dec, st=st, syl=syl, filters=filters,
                                 settings=ncaf.read_session_settings(d)))
        if not sessions:
            raise FileNotFoundError(f'No NCAF sessions (decisions.log) under {root}')

        dec = pd.concat([s['dec'] for s in sessions], ignore_index=True)
        dec = dec.sort_values('imec_onset_sample', kind='stable').reset_index(drop=True)
        onset_imec = dec.imec_onset_sample.values.astype(np.int64)
        onset_t = clock.ni_abs_sample_to_time(dec.ni_onset_sample.values)
        recorded = np.isfinite(onset_t)

        def imec_t(s):
            s = np.asarray(s, dtype=float)
            ok = np.isfinite(s)
            out = np.full(len(s), np.nan)
            out[ok] = clock.imec_abs_sample_to_time(s[ok].astype(np.int64))
            return out
        decision_t, pulse_t = imec_t(dec.decision_imec_sample), imec_t(dec.pulse_imec_sample)

        # ---- per-trial online spikes (from the trial's own session) ----------------
        st_by_session = {s['label']: s['st'] for s in sessions}
        trial_spikes, window_count, spikes_logged = [], [], []
        for o, ws, we, lab in zip(onset_imec, dec.window_start_ms.values, dec.window_end_ms.values, dec.ncaf_session):
            st = st_by_session[lab]
            sel = st[(st >= o + pre) & (st <= o + post)]
            rel = (sel - o) / ifs * 1000
            trial_spikes.append(rel.astype(float))
            window_count.append(int(np.sum((rel >= ws) & (rel < we))))
            # spikeTimes.txt can stop before the session ends; an empty trial then means "not logged"
            spikes_logged.append(bool(len(st)) and o + post >= st.min() and o + pre <= st.max())
        window_count = np.array(window_count)
        spikes_logged = np.array(spikes_logged)

        with NWBHDF5IO(self.nwb_path, 'r+') as io:
            nwbfile = io.read()
            syllables = nwbfile.intervals['syllables']
            ttl = nwbfile.acquisition['ttl_events']
            units = nwbfile.units
            sdf = syllables.to_dataframe()
            ttl_df = ttl.to_dataframe()
            udf = units.to_dataframe(exclude={'spike_times_imec'})
            edf = nwbfile.electrodes.to_dataframe()

            # ---- feedback events: TTL line + XA1 bursts + NCAF triggers ------------
            fb_rows = np.flatnonzero(ttl_df.ttl_name.values == 'feedback')
            fb_on = ttl_df.timestamp.values[fb_rows]
            fb_dur = ttl_df.duration.values[fb_rows]
            fb_name = [k for k, v in cfg['ni']['analog'].items() if v == 'feedback_copy']
            xa_on = xa_off = xa_vol = np.array([])
            if fb_name:
                run = self.run_dir
                meta = run.ni_meta
                fs = sample_rate(meta)
                ch = int(fb_name[0])
                x = memmap_bin(run.ni_bin, meta)[:, ch].astype(np.float32) * np.float32(ni_volts_per_bit(meta, ch))
                a, b, xa_vol = detect_feedback_bursts(x, fs, p['xa1_threshold_v'], p['xa1_smooth_samples'], p['xa1_min_ms'])
                xa_on, xa_off = a / fs, b / fs
                del x

            # rows: every TTL feedback pulse, then XA1 bursts with no TTL pulse
            ev_ttl = list(range(len(fb_on)))
            ev_xa = list(nearest(xa_on, fb_on, tol)) if len(fb_on) else []
            used = set(i for i in ev_xa if i >= 0)
            for i in range(len(xa_on)):
                if i not in used:
                    ev_ttl.append(-1); ev_xa.append(i)
            ev_ttl, ev_xa = np.array(ev_ttl, dtype=np.int64), np.array(ev_xa, dtype=np.int64)
            ev_t = np.where(ev_ttl >= 0, fb_on[np.clip(ev_ttl, 0, None)] if len(fb_on) else np.nan,
                            xa_on[np.clip(ev_xa, 0, None)] if len(xa_on) else np.nan)
            # NCAF triggers -> nearest measured event; unmatched triggers become their own rows
            trig = np.flatnonzero(dec.pulse_imec_sample.notna().values)
            order = np.argsort(ev_t)
            ev_ttl, ev_xa, ev_t = ev_ttl[order], ev_xa[order], ev_t[order]
            k = nearest(ev_t, pulse_t[trig], tol)
            ev_trig = np.full(len(ev_t), -1, dtype=np.int64)
            for ti, ki in zip(trig, k):
                if ki >= 0 and ev_trig[ki] < 0:
                    ev_trig[ki] = ti
            extra = [ti for ti, ki in zip(trig, k) if ki < 0 or ev_trig[ki] != ti]
            ev_ttl = np.r_[ev_ttl, np.full(len(extra), -1)]
            ev_xa = np.r_[ev_xa, np.full(len(extra), -1)]
            ev_trig = np.r_[ev_trig, extra].astype(np.int64)
            ev_t = np.r_[ev_t, pulse_t[extra]]
            order = np.argsort(ev_t, kind='stable')  # NaN (unrecorded) last
            ev_ttl, ev_xa, ev_trig, ev_t = ev_ttl[order], ev_xa[order], ev_trig[order], ev_t[order]
            pick = lambda arr, idx: np.where(idx >= 0, arr[np.clip(idx, 0, None)] if len(arr) else np.nan, np.nan)
            trial_feedback = np.full(len(dec), -1, dtype=np.int64)
            trial_feedback[ev_trig[ev_trig >= 0]] = np.flatnonzero(ev_trig >= 0)
            feedback_events = make_table(
                DynamicTable, 'feedback_events',
                'Feedback deliveries from three sources: the NI feedback TTL line, noise bursts on the '
                'feedback copy (XA1), and NCAF TRIGGER log lines. Rows are matched within '
                f"{p['link_tol_ms']} ms; a row seen by only some sources has the others NaN/False.", {
                    'timestamp': (np.where(ev_ttl >= 0, pick(fb_on, ev_ttl), np.where(ev_xa >= 0, pick(xa_on, ev_xa), ev_t)),
                                  'best measured onset (s): TTL onset, else XA1 onset, else logged pulse time'),
                    'recorded': (np.isfinite(ev_t), 'inside a recorded segment'),
                    'on_ttl': (ev_ttl >= 0, 'seen on the feedback TTL line'),
                    'on_xa1': (ev_xa >= 0, 'seen as a noise burst on the feedback copy (XA1)'),
                    'in_ncaf_log': (ev_trig >= 0, 'logged as a TRIGGER by NCAF'),
                    'ncaf_session': (np.where(ev_trig >= 0, dec.ncaf_session.values[np.clip(ev_trig, 0, None)], '').astype(str),
                                     'NCAF session that logged it ("" if not logged)'),
                    'ttl_event': (optional_link(np.where(ev_ttl >= 0, fb_rows[np.clip(ev_ttl, 0, None)], -1)),
                                  'row in acquisition/ttl_events (feedback line)', ttl),
                    'ttl_onset': (pick(fb_on, ev_ttl), 'feedback TTL onset (s)'),
                    'ttl_duration': (pick(fb_dur, ev_ttl), 'feedback TTL duration (s)'),
                    'xa1_onset': (pick(xa_on, ev_xa), 'XA1 burst onset (s)'),
                    'xa1_offset': (pick(xa_off, ev_xa), 'XA1 burst offset (s)'),
                    'xa1_vol_db': (pick(xa_vol, ev_xa), 'mean 10*log10(|V|) over the XA1 burst'),
                    'logged_pulse_time': (pick(pulse_t, ev_trig), 'NCAF pulse_imec_sample on the NI clock (s)'),
                    'logged_pulse_ms': (pick(dec.pulse_ms.values, ev_trig), 'NCAF pulse latency from syllable onset (ms)'),
                    'pulse_imec_sample': (np.where(ev_trig >= 0, dec.pulse_imec_sample.fillna(-1).values[np.clip(ev_trig, 0, None)], -1).astype(np.int64),
                                          'absolute imec sample from the NCAF log (-1 if not logged)'),
                })

            # ---- trials ----------------------------------------------------------
            syl_link = nearest(sdf.start_time.values, onset_t, 1e-3)
            syl_link = np.where((syl_link >= 0) & (sdf.code.values[np.clip(syl_link, 0, None)] == dec.code.values), syl_link, -1)
            ncaf_trials = make_table(
                TimeIntervals, 'ncaf_trials',
                f'NCAF decisions from {root}, one per detected target syllable, across all NCAF sessions '
                '(see intervals/ncaf_sessions). Trials that fell between saved trigger files have '
                'recorded=False and NaN times.', {
                    'start_time': (onset_t, 'targeted syllable onset (NI clock, from ni_onset_sample; NaN if not recorded)'),
                    'stop_time': (np.where(np.isfinite(decision_t), decision_t, onset_t), 'decision time if logged, else onset'),
                    'recorded': (recorded, 'inside a recorded segment'),
                    'ncaf_session': (dec.ncaf_session.astype(str).values, 'NCAF session (ncaf_outs subfolder)'),
                    'code': (dec.code.values, 'syllable code'),
                    'mode': (dec['mode'].astype(str).values, 'push_up / push_down'),
                    'closed': (dec.closed.astype(str).values,
                               'how the trial ended: complete = counting window elapsed and a decision was made; '
                               'shutdown = NCAF stopped while the window was open; blanked = detection discarded '
                               'because it came right after a feedback pulse (no count or decision)'),
                    'count': (dec['count'].values.astype(float), 'online spike count in the counting window, as logged (NaN if blanked)'),
                    'total_count': (dec.total_count.values.astype(float),
                                    'total_count as logged on SYLLABLE lines (newer count rule; NaN where not logged)'),
                    'window_count': (window_count, 'count recomputed from spikeTimes.txt in the counting window '
                                     '(only meaningful where spikes_logged)'),
                    'threshold': (dec.threshold.values.astype(float), 'count threshold in effect (NaN if blanked)'),
                    'triggered': (dec.triggered.values.astype(bool), 'feedback delivered'),
                    'window_start_ms': (dec.window_start_ms.values, 'counting window start (ms after onset)'),
                    'window_end_ms': (dec.window_end_ms.values, 'counting window end (ms after onset)'),
                    'ms_after_pulse': (dec.ms_after_pulse.values.astype(float), 'blanked rows: ms after the feedback pulse'),
                    'spike_times': (trial_spikes, f"online-detected spikes (spikeTimes.txt) from {p['trial_window_ms'][0]} "
                                    f"to {p['trial_window_ms'][1]} ms around onset, in ms relative to onset"),
                    'spikes_logged': (spikes_logged, 'trial lies within the span covered by spikeTimes.txt '
                                      '(False -> spike_times is empty because nothing was logged)'),
                    'spikes_ms': (list(dec.spikes_ms.values), 'online spike times relative to onset (ms), from decisions.log'),
                    'sub_counts': (list(dec.sub_counts.values), 'spike counts in sub-windows (decisions.log)'),
                    'pair_counts': (list(dec.pair_counts.values), 'spike counts in paired sub-windows (decisions.log)'),
                    'decision_time': (decision_t, 'decision time (NI clock)'),
                    'pulse_time': (pulse_t, 'logged feedback pulse time (NI clock; NaN if not triggered)'),
                    'pulse_ms': (dec.pulse_ms.values, 'feedback pulse latency from onset (ms)'),
                    'syllable': (optional_link(syl_link), 'row in intervals/syllables (same onset and code)', syllables),
                    'feedback_event': (optional_link(trial_feedback), 'row in processing/ncaf/feedback_events', feedback_events),
                    'ni_onset_sample': (dec.ni_onset_sample.values, 'absolute NI sample from the log'),
                    'imec_onset_sample': (onset_imec, 'absolute imec sample from the log'),
                })

            # ---- per session: target unit and online spikes -------------------------
            cand_rows, spk_rows, sess_rows, param_rows, syl_rows = [], [], [], [], []
            for s in sessions:
                lab, st = s['label'], s['st']
                st_t = clock.imec_abs_sample_to_time(st)
                filt = s['filters'][0] if s['filters'] else None
                filt_ch = filt['channels'] if filt is not None else np.array([], dtype=int)
                cands, selected = score_target_units(udf, edf, st_t[np.isfinite(st_t)], filt_ch,
                                                     p['match_window_ms'] / 1000, p['match_max_dist_um'], p['n_candidates'])
                for rank, c in enumerate(cands, 1):
                    cand_rows.append(dict(c, ncaf_session=lab, rank=rank, selected=c['unit_row'] == selected,
                                          selected_without_filter=(c['unit_row'] == selected) and filt is None))

                # online spikes -> this session's trials (row ids in the combined, time-sorted table)
                rows_s = np.flatnonzero(dec.ncaf_session.values == lab)
                on_s = onset_imec[rows_s]
                k = np.searchsorted(on_s, st, side='right') - 1
                kc = np.clip(k, 0, None)
                rel = (st - on_s[kc]) / ifs * 1000 if len(on_s) else np.full(len(st), np.nan)
                in_trial = (k >= 0) & (rel <= p['trial_window_ms'][1])
                k2 = np.clip(k + 1, 0, max(len(on_s) - 1, 0))
                rel2 = (st - on_s[k2]) / ifs * 1000 if len(on_s) else np.full(len(st), np.nan)
                pre_next = ~in_trial & (k + 1 < len(on_s)) & (rel2 >= p['trial_window_ms'][0])
                local = np.where(in_trial, kc, np.where(pre_next, k2, -1))
                trial_idx = np.where(local >= 0, rows_s[np.clip(local, 0, None)] if len(rows_s) else -1, -1)
                ti = np.clip(trial_idx, 0, None)
                trel = np.where(trial_idx >= 0, (st - onset_imec[ti]) / ifs * 1000, np.nan)
                in_win = (trial_idx >= 0) & (trel >= dec.window_start_ms.values[ti]) & (trel < dec.window_end_ms.values[ti])
                dec_s = dec.iloc[rows_s]
                dec_spk = np.sort(np.concatenate([o + np.asarray(m) * ifs / 1000 for o, m in
                                                  zip(dec_s.imec_onset_sample, dec_s.spikes_ms)] + [np.array([])]))
                if selected >= 0:
                    usp = udf.spike_times.iloc[selected]
                    m = nearest(usp, st_t, p['match_window_ms'] / 1000)
                    lag = np.where(m >= 0, (usp[np.clip(m, 0, None)] - st_t) * 1e3, np.nan)
                    matched = np.where(m >= 0, selected, -1)
                else:
                    lag, matched = np.full(len(st), np.nan), np.full(len(st), -1)
                spk_rows.append(pd.DataFrame(dict(
                    timestamp=st_t, recorded=np.isfinite(st_t), imec_sample=st, ncaf_session=lab,
                    trial=trial_idx, trial_latency_ms=trel, in_count_window=in_win,
                    in_spikes_ms=nearest(dec_spk, st, 2) >= 0, matched_unit=matched, matched_lag_ms=lag)))

                # session summary
                d_s = dec_s[dec_s.closed != 'blanked']
                samples = np.r_[dec_s.imec_onset_sample.values, st, s['syl'].imec_sample.values].astype(np.int64)
                t_all = clock.imec_abs_sample_to_time(samples)
                t_ok = t_all[np.isfinite(t_all)]
                ws, we = (dec_s.window_start_ms.dropna(), dec_s.window_end_ms.dropna())
                sess_rows.append(dict(
                    start_time=float(t_ok.min()) if len(t_ok) else np.nan, stop_time=float(t_ok.max()) if len(t_ok) else np.nan,
                    ncaf_session=lab, folder=str(s['dir']),
                    first_imec_sample=int(samples.min()), last_imec_sample=int(samples.max()),
                    acq_start_min=float((samples.min() - clock.raw_files.imec_first_sample.iloc[0]) / ifs / 60)
                    if clock.raw_files is not None else np.nan,
                    acq_stop_min=float((samples.max() - clock.raw_files.imec_first_sample.iloc[0]) / ifs / 60)
                    if clock.raw_files is not None else np.nan,
                    target_code=int(d_s.code.mode().iloc[0]) if len(d_s) else -1,
                    mode=str(d_s['mode'].mode().iloc[0]) if len(d_s) else '',
                    window_start_ms=float(ws.iloc[0]) if len(ws) else np.nan,
                    window_end_ms=float(we.iloc[0]) if len(we) else np.nan,
                    template=int(filt['template']) if filt is not None else -1,
                    target_unit=int(selected),
                    logs_total_count=bool(d_s.total_count.notna().any()),
                    n_decisions=int(len(d_s)), n_triggered=int(d_s.triggered.sum()),
                    n_blanked=int((dec_s.closed == 'blanked').sum()), n_online_spikes=int(len(st)),
                    settings=json.dumps(s['settings'], default=str) if s['settings'] else ''))
                param_rows.append(dict(
                    ncaf_session=lab, template=int(filt['template']) if filt is not None else -1,
                    channels=filt['channels'].astype(np.int64) if filt is not None else np.array([], dtype=np.int64),
                    threshold=float(filt['threshold']) if filt is not None else np.nan,
                    car_shank=int(filt['car_shank']) if filt is not None else -1,
                    filter=filt['filter'].ravel() if filt is not None else np.array([], dtype=float),
                    filter_n_samples=int(filt['filter'].shape[-1]) if filt is not None else 0))
                syl_rows.append(s['syl'])

            cand = pd.DataFrame(cand_rows)
            target = make_table(
                DynamicTable, 'target_unit_candidates',
                'Offline units scored against each NCAF session\'s online-detected spikes (the filter template '
                'comes from the baseline sort used to build the filter, not this session\'s Kilosort ids). '
                f"score = (frac - chance)/(1 - chance) within +-{p['match_window_ms']} ms; selected = best score within "
                f"{p['match_max_dist_um']} um of the filter channels (or best overall if the session has no filter).", {
                    'ncaf_session': (cand.ncaf_session.astype(str).values, 'NCAF session'),
                    'rank': (cand['rank'].values, 'rank by score within the session'),
                    'unit': (cand.unit_row.values.astype(np.int64), 'row in units', units),
                    'kilosort_id': (cand.kilosort_id.values, 'Kilosort cluster id in this recording'),
                    'group': (cand.group.astype(str).values, 'Kilosort group'),
                    'score': (cand.score.values, 'chance-corrected match fraction'),
                    'match_frac': (cand.match_frac.values, 'fraction of online spikes with a unit spike in the window'),
                    'chance': (cand.chance.values, 'expected match fraction from the unit rate alone'),
                    'dist_um': (cand.dist_um.values, 'distance from unit position to the filter channels (NaN without filter)'),
                    'median_lag_ms': (cand.median_lag_ms.values, 'median (offline - online) spike time of matches'),
                    'selected': (cand.selected.values, 'chosen as the session\'s online target'),
                    'selected_without_filter': (cand.selected_without_filter.values,
                                                'chosen by score alone because the session has no filter files'),
                })

            spk = pd.concat(spk_rows, ignore_index=True).sort_values('imec_sample', kind='stable').reset_index(drop=True)
            online = make_table(
                DynamicTable, 'online_spike_events',
                'Target spikes detected live by NCAF (spikeTimes.txt of every session), all of them. '
                'spikeTimes.txt can stop before a session ends.', {
                    'timestamp': (spk.timestamp.values, 'NI clock (s); NaN if between saved trigger files'),
                    'recorded': (spk.recorded.values, 'inside a recorded segment'),
                    'imec_sample': (spk.imec_sample.values, 'absolute imec sample from the live stream'),
                    'ncaf_session': (spk.ncaf_session.astype(str).values, 'NCAF session'),
                    'trial': (optional_link(spk.trial.values), f"row in intervals/ncaf_trials (same session) whose "
                              f"{p['trial_window_ms']} ms window contains this spike", ncaf_trials),
                    'trial_latency_ms': (spk.trial_latency_ms.values, 'time from that trial\'s syllable onset (ms)'),
                    'in_count_window': (spk.in_count_window.values, 'inside that trial\'s counting window'),
                    'in_spikes_ms': (spk.in_spikes_ms.values, 'listed in a decisions.log spikes_ms entry'),
                    'matched_unit': (optional_link(spk.matched_unit.values), 'the session\'s selected target unit, if it '
                                     f"has a spike within +-{p['match_window_ms']} ms", units),
                    'matched_lag_ms': (spk.matched_lag_ms.values, 'offline (Kilosort) minus online spike time (ms)'),
                })

            syl_log = pd.concat(syl_rows, ignore_index=True).sort_values('imec_sample', kind='stable').reset_index(drop=True)
            syl_t = clock.ni_abs_sample_to_time(syl_log.ni_sample.values)
            sl = nearest(sdf.start_time.values, syl_t, 1e-3)
            sl = np.where((sl >= 0) & (sdf.code.values[np.clip(sl, 0, None)] == syl_log.code.values), sl, -1)
            syllable_times = make_table(DynamicTable, 'syllable_times', 'syllableTimes.txt of every session: all online syllable detections', {
                'code': (syl_log.code.values, 'syllable code'),
                'timestamp': (syl_t, 'NI time (NaN if not recorded)'),
                'recorded': (np.isfinite(syl_t), 'inside a recorded segment'),
                'ncaf_session': (syl_log.ncaf_session.astype(str).values, 'NCAF session'),
                'syllable': (optional_link(sl), 'row in intervals/syllables (same onset and code)', syllables),
                'ni_sample': (syl_log.ni_sample.values, 'absolute NI sample'),
                'imec_sample': (syl_log.imec_sample.values, 'absolute imec sample')})

            ss = pd.DataFrame(sess_rows)
            ncaf_sessions = make_table(
                TimeIntervals, 'ncaf_sessions',
                'One row per NCAF session (ncaf_outs subfolder), oldest first. start/stop = first/last logged event '
                'inside the recording (NI clock); acq_*_min = the full logged span in minutes since acquisition start.', {
                    'start_time': (ss.start_time.values, 'first logged event inside the recording (s)'),
                    'stop_time': (ss.stop_time.values, 'last logged event inside the recording (s)'),
                    'ncaf_session': (ss.ncaf_session.astype(str).values, 'session label (folder name)'),
                    'folder': (ss.folder.astype(str).values, 'source folder'),
                    'first_imec_sample': (ss.first_imec_sample.values, 'first logged absolute imec sample'),
                    'last_imec_sample': (ss.last_imec_sample.values, 'last logged absolute imec sample'),
                    'acq_start_min': (ss.acq_start_min.values, 'start, minutes since acquisition start'),
                    'acq_stop_min': (ss.acq_stop_min.values, 'stop, minutes since acquisition start'),
                    'target_code': (ss.target_code.values, 'targeted syllable code'),
                    'mode': (ss['mode'].astype(str).values, 'push_up / push_down'),
                    'window_start_ms': (ss.window_start_ms.values, 'counting window start (ms after onset)'),
                    'window_end_ms': (ss.window_end_ms.values, 'counting window end (ms after onset)'),
                    'template': (ss.template.values, 'filter template id in the baseline sort (-1 if no filter files)'),
                    'target_unit': (ss.target_unit.values, 'row in units selected as the online target (-1 if none)'),
                    'logs_total_count': (ss.logs_total_count.values, 'SYLLABLE lines log total_count (newer count rule)'),
                    'n_decisions': (ss.n_decisions.values, 'decisions (excluding blanked)'),
                    'n_triggered': (ss.n_triggered.values, 'decisions with feedback'),
                    'n_blanked': (ss.n_blanked.values, 'blanked detections'),
                    'n_online_spikes': (ss.n_online_spikes.values, 'lines in spikeTimes.txt'),
                    'settings': (ss.settings.astype(str).values, 'session.yaml written by NCAF, as JSON ("" if absent)'),
                })

            pr = pd.DataFrame(param_rows)
            params = make_table(DynamicTable, 'params', 'NCAF template-matching filters (filters/*.bin), one row per session', {
                'ncaf_session': (pr.ncaf_session.astype(str).values, 'NCAF session'),
                'template': (pr.template.values, 'template id in the baseline sort used to build the filter '
                             '(not a Kilosort id of this recording; see target_unit_candidates); -1 if missing'),
                'channels': (list(pr.channels.values), 'channels used by the filter'),
                'threshold': (pr.threshold.values, 'detection threshold'),
                'car_shank': (pr.car_shank.values, 'shank used for CAR'),
                'filter': (list(pr['filter'].values), 'filter weights, flattened (n_channels x n_samples)'),
                'filter_n_samples': (pr.filter_n_samples.values, 'samples per channel in filter')})

            mod = nwbfile.create_processing_module('ncaf', f'NCAF closed-loop outputs from {root}')
            mod.add(feedback_events)
            nwbfile.add_time_intervals(ncaf_trials)
            nwbfile.add_time_intervals(ncaf_sessions)
            mod.add(online)
            mod.add(syllable_times)
            mod.add(target)
            mod.add(params)
            io.write(nwbfile)
