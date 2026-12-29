"""events.csv for a Neuropixels sort: NI digital events on the clock phy shows.

Same table the Intan pipeline writes (songephys.postprocess.events_table), so the phy
EventAlignedView plugin reads it unchanged. The times differ from the NWB's: phy plots
spike_times.npy / fs, i.e. *imec* tcat seconds, so the NI edges are mapped NI -> imec
here. The NI time of each event (the NWB clock) is kept in ``time_ni_s``.

Stim trains are numbered in order (a new bout after a gap > 5 s) and take polarity /
current_ua from the session's ``stim_bouts`` in the bird config, as in the Intan site_config:

    sessions:
      <run>:
        stim_bouts:
        - {bout: 0, polarity: '-', current_ua: 500}
"""
import numpy as np
import pandas as pd

from ..preprocess.ephys.stim_artifact import annotate_bouts, group_bouts
from .spikeglx import decode_bits, memmap_bin, ni_digital_word_index, sample_rate

BOUT_GAP_S = 5.0


def npx_events_table(word, ni_fs, imec_fs, clock, digital_lines, code_lines=(), stim_bouts=None,
                     bout_gap_s=BOUT_GAP_S, stim_window_ms=None, stim_name='stim'):
    """Events table from the NI digital word (see module docstring).

    digital_lines: {line: name}; 'sync' and the syllable code lines are skipped."""
    parts = []
    for line, name in sorted((int(k), str(v)) for k, v in digital_lines.items()):
        name = name.lower()
        if name == 'sync' or line in [int(l) for l in code_lines]:
            continue
        d = np.diff(decode_bits(word, line).astype(np.int8))
        rise, fall = np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1
        if len(rise) == 0:
            continue
        stop = np.r_[fall, len(word)][np.searchsorted(fall, rise, side='right')]
        df = pd.DataFrame({'time_ni_s': rise / ni_fs, 'event': name, 'duration_ms': (stop - rise) / ni_fs * 1e3})
        if name == 'stim':
            bout = group_bouts(rise, ni_fs, bout_gap_s)
            ann = {b['bout']: b for b in annotate_bouts([{'bout': int(b)} for b in np.unique(bout)], stim_bouts)}
            df['delivered'] = True      # every TTL; artefacts are not checked here
            df['bout'] = bout
            df['polarity'] = [ann[b]['polarity'] for b in bout]
            df['current_ua'] = [ann[b]['current_ua'] for b in bout]
        if stim_window_ms is not None and name == stim_name:
            df['blank_start_ms'], df['blank_stop_ms'] = [float(x) for x in stim_window_ms]
        parts.append(df)
    if not parts:
        return pd.DataFrame(columns=['time_s', 'sample', 'event', 'duration_ms', 'time_ni_s'])
    df = pd.concat(parts, ignore_index=True)
    t = clock.ni_to_imec(df.time_ni_s.to_numpy())
    df.insert(0, 'time_s', t)
    df.insert(1, 'sample', np.round(t * imec_fs).astype(np.int64))
    return df.sort_values(['time_s', 'event'], kind='stable').reset_index(drop=True)


def session_events_table(cfg, session, clock):
    """npx_events_table for one session of a BirdConfig."""
    run = cfg.catgt_run(session)
    meta = run.ni_meta
    word = np.ascontiguousarray(memmap_bin(run.ni_bin, meta)[:, ni_digital_word_index(meta)])
    return npx_events_table(word, sample_rate(meta), sample_rate(run.ap_meta), clock,
                            cfg['ni']['digital_lines'], cfg['ni']['syllable_code_lines'],
                            cfg.session(session).get('stim_bouts'),
                            stim_window_ms=(cfg['stim_blank'] or {}).get('window_ms'),
                            stim_name=(cfg['stim_blank'] or {}).get('line', 'stim').lower())
