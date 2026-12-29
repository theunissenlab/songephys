"""Blank electrical-stimulation artefacts in a copy of the raw SpikeGLX probe files, before CatGT.

CatGT's band-pass smears an artefact over several ms on both sides of the pulse, where Kilosort
then finds spikes. Here each pulse's window is replaced by a straight line (per channel) in a copy
of the raw files, and CatGT runs on the copy. The original recording is only read.

Switched on in the bird config (off by default):

    stim_blank:
      window_ms: [-0.5, 2.0]     # around each rising edge of the stim line
      line: stim                 # name in ni.digital_lines

Spikes inside the window are lost; events.csv gives it as blank_start_ms / blank_stop_ms.
"""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .spikeglx import decode_bits, memmap_bin, n_samples, ni_digital_word_index, read_meta, sample_rate
from .sync import NIClock

EDGE_SAMPLES = 6         # samples averaged on each side for the line's end points
IMEC_SYNC_BIT = 6


def rising(x):
    return np.flatnonzero(np.diff(np.asarray(x).astype(np.int8)) == 1) + 1


def stim_line(cfg):
    name = cfg['stim_blank'].get('line', 'stim')
    lines = [int(k) for k, v in cfg['ni']['digital_lines'].items() if v == name]
    if len(lines) != 1:
        raise ValueError("stim_blank.line %r must name exactly one ni.digital_lines entry" % name)
    return lines[0]


def blank_windows_inplace(data, frames, start, stop, n_chan):
    """Replace data[f+start : f+stop, :n_chan] by a line between the means just outside, for each f.
    data: (samples, channels) int16, writable. Returns the merged [a, b) windows."""
    win = []
    for f in np.sort(np.asarray(frames, np.int64)):
        a, b = max(0, int(f) + start), min(len(data), int(f) + stop)
        if b <= a:
            continue
        if win and a <= win[-1][1] + EDGE_SAMPLES:
            win[-1][1] = max(b, win[-1][1])
        else:
            win.append([a, b])
    for a, b in win:
        pre = np.asarray(data[max(0, a - EDGE_SAMPLES):a, :n_chan], float)
        post = np.asarray(data[b:b + EDGE_SAMPLES, :n_chan], float)
        l = pre.mean(0) if len(pre) else post.mean(0)
        r = post.mean(0) if len(post) else l
        w = (np.arange(b - a) + 1.0)[:, None] / (b - a + 1)
        data[a:b, :n_chan] = np.round(l * (1 - w) + r * w).astype(np.int16)
    return np.array(win, np.int64).reshape(-1, 2)


def blank_file(ni_bin, ap_bin, ap_out, line, window_ms, chunk_s=20.0):
    """Copy one ap.bin to ap_out with the stim windows blanked. Returns a table of the windows."""
    ni_meta, ap_meta = read_meta(ni_bin), read_meta(ap_bin)
    ni_fs, fs = sample_rate(ni_meta), sample_rate(ap_meta)
    ap = memmap_bin(ap_bin, ap_meta)
    n, nch = ap.shape
    word = np.ascontiguousarray(memmap_bin(ni_bin, ni_meta)[:, ni_digital_word_index(ni_meta)])
    sync = np.zeros(n, bool)
    step = int(chunk_s * fs)
    with open(ap_out, 'wb') as f:
        for a in range(0, n, step):
            x = np.array(ap[a:a + step])
            sync[a:a + step] = decode_bits(x[:, -1], IMEC_SYNC_BIT)
            x.tofile(f)
    clock = NIClock(pd.DataFrame({'smp_nidq': [0], 'smp_imap0': [0]}), rising(sync) / fs,
                    rising(decode_bits(word, int(ni_meta['syncNiChan']))) / ni_fs, fs, ni_fs, len(word), n)
    t_ni = rising(decode_bits(word, line)) / ni_fs
    if len(t_ni) and clock.piece_summary.n_pairs[0] == 0:
        raise ValueError("no sync edges paired in %s: cannot place the stim pulses on the probe clock" % ap_bin)
    frames = np.round(clock.ni_to_imec(t_ni) * fs).astype(np.int64)
    start, stop = [int(round(w * fs / 1e3)) for w in window_ms]
    out = np.memmap(ap_out, np.int16, 'r+', shape=(n, nch))
    win = blank_windows_inplace(out, frames, start, stop, nch - 1)      # last channel = sync word
    out.flush()
    del out
    return pd.DataFrame(win, columns=['start_sample', 'stop_sample']), len(t_ni)


def blank_run(cfg, session, probes, t_range, out_root):
    """Blanked copy of the raw run folder under out_root; returns the windows table."""
    s = cfg.session(session); run_g = s['run_g']
    src, dst = cfg.raw_run_dir(session), Path(out_root) / run_g
    line, rows = stim_line(cfg), []
    for t in range(t_range[0], t_range[1] + 1):
        ni = src / f'{run_g}_t{t}.nidq.bin'
        dst.mkdir(parents=True, exist_ok=True)
        for p in (ni, ni.with_suffix('.meta')):
            shutil.copy2(p, dst / p.name)
        for pr in probes:
            d = f'{run_g}_imec{pr}'
            (dst / d).mkdir(exist_ok=True)
            ap = src / d / f'{run_g}_t{t}.imec{pr}.ap.bin'
            part = dst / d / (ap.name + '.partial')
            win, n_pulses = blank_file(ni, ap, part, line, cfg['stim_blank']['window_ms'])
            os.replace(part, dst / d / ap.name)
            shutil.copy2(ap.with_suffix('.meta'), dst / d / ap.with_suffix('.meta').name)
            print('t%d imec%d: blanked %d windows for %d stim pulses' % (t, pr, len(win), n_pulses), flush=True)
            rows.append(win.assign(t_index=t, probe=pr))
    return pd.concat(rows, ignore_index=True)
