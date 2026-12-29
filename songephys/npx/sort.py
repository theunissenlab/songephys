"""CatGT -> Kilosort 4 -> NI-clock alignment for SpikeGLX runs.

Replaces /home/brian/ksTest/ecephys_spike_sorting/.../sglx_multi_run_pipeline.py
for our use (same CatGT and KS4 settings by default), without the
ecephys_spike_sorting dependency. Outputs land in the same places that pipeline
used ({processed_dir}/catgt_{run}_g{gate}/{run}_g{gate}_imec{p}/imec{p}_ks4), so
runs sorted by either pipeline can be converted to NWB.

Clock: NI is the master. CatGT does not pick a clock (it only extracts sync
edges per stream); the clock is chosen when spike times are mapped. We write
  spike_times_sec.npy        spike times on the imec clock (seconds, tcat)
  spike_times_ni_sec.npy     spike times on the NI clock   (used for NWB)
  spike_times_ni_tprime.npy  TPrime with -tostream = NI sync edges (cross-check)
  events.csv                 stim / other NI digital events on the imec clock (for phy)
"""
import glob
import os
import re
import shutil
import subprocess
from pathlib import Path

import luigi
import numpy as np

from .config import BirdConfig
from .spikeglx import read_meta, sample_rate, raw_file_table, read_edges
from .sync import build_ni_clock


def parse_trigger_range(raw_run_dir, run_g, probe, triggers):
    """'start,end' style trigger spec -> (first, last) from the files on disk."""
    first, last = [x.strip() for x in str(triggers).split(',')]
    if first == 'start' or last == 'end':
        files = glob.glob(str(Path(raw_run_dir) / f'{run_g}_imec{probe}' / f'{run_g}_t*.imec{probe}.ap.bin'))
        ts = sorted(int(re.search(r'_t(\d+)\.imec', f).group(1)) for f in files)
        if len(ts) == 0:
            raise FileNotFoundError(f"No raw ap.bin files for {run_g} imec{probe} in {raw_run_dir}")
        first = ts[0] if first == 'start' else int(first)
        last = ts[-1] if last == 'end' else int(last)
    return int(first), int(last)


def catgt_command(cfg, name):
    s = cfg.session(name)
    c = cfg['catgt']
    probes = ','.join(str(p) for p in s['probes'])
    t0, t1 = parse_trigger_range(cfg.raw_run_dir(name), s['run_g'], s['probes'][0], s['triggers'])
    raw_dir = cfg.blanked_raw_dir if cfg['stim_blank'] else cfg['raw_dir']
    args = [
        f"-dir={raw_dir}", f"-run={name}", f"-g={s['gate']}", f"-t={t0},{t1}",
        '-ni', '-ap', f'-prb={probes}', f"-{c['car_mode']}",
    ] + c['options'].split() + c['extractors'].split() + [f"-dest={cfg['processed_dir']}"]
    # Linux runit.sh takes all CatGT arguments as one string; CatGT.exe / runit.bat on Windows
    # take them as separate arguments (one quoted string would reach CatGT as a single argument).
    if str(c['path']).lower().endswith('.sh'):
        return [c['path'], ' '.join(args)]
    return [c['path']] + args


class NPXTask(luigi.Task):
    config = luigi.Parameter()
    session = luigi.Parameter()

    @property
    def cfg(self):
        return BirdConfig(self.config)


class BlankStimRaw(NPXTask):
    """Copy of the raw run with the stim artefacts blanked (stim_blank in the config)."""
    def output(self):
        return luigi.LocalTarget(str(self.cfg.blanked_raw_dir / (self.cfg.session(self.session)['run_g'] + '_blank_windows.csv')))

    def run(self):
        from .blank import blank_run
        cfg = self.cfg
        s = cfg.session(self.session)
        t = parse_trigger_range(cfg.raw_run_dir(self.session), s['run_g'], s['probes'][0], s['triggers'])
        df = blank_run(cfg, self.session, s['probes'], t, cfg.blanked_raw_dir)
        df.to_csv(self.output().path, index=False)      # last: marks completion


class RunCatGT(NPXTask):
    def requires(self):
        # not once CatGT has run, so the blanked copy can be deleted afterwards
        run = self.cfg.catgt_run(self.session)
        if self.cfg['stim_blank'] and not (run.ni_bin.exists() and run.ap_bin.exists()):
            return BlankStimRaw(config=self.config, session=self.session)
        return []

    def output(self):
        run = self.cfg.catgt_run(self.session)
        return {'ni_bin': luigi.LocalTarget(str(run.ni_bin)),
                'ap_bin': luigi.LocalTarget(str(run.ap_bin)),
                'raw_files': luigi.LocalTarget(str(run.raw_files_csv()))}

    def run(self):
        cfg = self.cfg
        run = cfg.catgt_run(self.session)
        if not (run.ni_bin.exists() and run.ap_bin.exists()):
            cmd = catgt_command(cfg, self.session)
            print('Running CatGT:', ' '.join(cmd))
            # CatGT writes CatGT.log in the cwd; keep it with the output
            os.makedirs(cfg['processed_dir'], exist_ok=True)
            subprocess.run(cmd, check=True, cwd=cfg['processed_dir'])
            if not run.ap_bin.exists():
                raise RuntimeError(f"CatGT did not produce {run.ap_bin}; see CatGT.log in {cfg['processed_dir']}")
        # cache the raw per-trigger file timing so NWB conversion works after raw data is archived
        s = cfg.session(self.session)
        df = raw_file_table(cfg.raw_run_dir(self.session), s['run_g'], run.probe)
        df.to_csv(run.raw_files_csv(), index=False)
        # keep a copy of the NCAF live outputs with the processed data for the same reason
        ncaf_raw = cfg.raw_run_dir(self.session) / cfg['ncaf']['subdir']
        if ncaf_raw.exists():
            shutil.copytree(ncaf_raw, run.dir / cfg['ncaf']['subdir'], dirs_exist_ok=True)


def meta_to_ks_probe(ap_meta):
    """Kilosort probe dict from a SpikeGLX imec meta (snsGeomMap). Shanks are labeled 1..N
    to match the chanMap.mat files written by ecephys_spike_sorting."""
    geom = re.findall(r'\(([^)]*)\)', ap_meta['snsGeomMap'])
    header = geom[0].split(',')
    shank_pitch = float(header[2])
    entries = [tuple(float(x) for x in g.split(':')) for g in geom[1:]]
    shank = np.array([e[0] for e in entries])
    x = np.array([e[1] for e in entries]) + shank * shank_pitch
    y = np.array([e[2] for e in entries])
    n = len(entries)
    return {'chanMap': np.arange(n), 'xc': x, 'yc': y, 'kcoords': shank + 1, 'n_chan': n}


class RunKilosort4(NPXTask):
    def requires(self):
        return RunCatGT(config=self.config, session=self.session)

    def output(self):
        ks = self.cfg.ks_dir(self.session)
        return {'spike_times': luigi.LocalTarget(str(ks / 'spike_times.npy')),
                'spike_times_sec': luigi.LocalTarget(str(ks / 'spike_times_sec.npy'))}

    def run(self):
        from kilosort import run_kilosort
        cfg = self.cfg
        run = cfg.catgt_run(self.session)
        ks_dir = cfg.ks_dir(self.session)
        meta = run.ap_meta
        fs = sample_rate(meta)
        if not (ks_dir / 'spike_times.npy').exists():
            k = cfg['kilosort']
            settings = dict(k['settings'])
            settings['n_chan_bin'] = int(meta['nSavedChans'])
            settings['fs'] = fs
            if settings.get('tmax', -1) < 0:
                settings['tmax'] = np.inf
            ks_dir.mkdir(parents=True, exist_ok=True)
            run_kilosort(settings, probe=meta_to_ks_probe(meta), filename=run.ap_bin,
                         results_dir=ks_dir, data_dtype='int16', do_CAR=k['do_CAR'],
                         save_extra_vars=k['save_extra_vars'], verbose_console=True)
        if not (ks_dir / 'spike_times_sec.npy').exists():
            st = np.load(ks_dir / 'spike_times.npy')
            np.save(ks_dir / 'spike_times_sec.npy', (st / fs).astype(np.float64))


class AlignSpikesToNI(NPXTask):
    """Spike times on the NI clock (spike_times_ni_sec.npy), plus TPrime cross-check."""

    def requires(self):
        return RunKilosort4(config=self.config, session=self.session)

    def output(self):
        ks = self.cfg.ks_dir(self.session)
        return luigi.LocalTarget(str(ks / 'spike_times_ni_sec.npy'))

    def run(self):
        cfg = self.cfg
        run = cfg.catgt_run(self.session)
        ks_dir = cfg.ks_dir(self.session)
        st = np.load(ks_dir / 'spike_times_sec.npy').ravel()

        clock = build_ni_clock(run)
        clock.piece_summary.to_csv(ks_dir / 'ni_clock_pieces.csv', index=False)
        st_ni = clock.imec_to_ni(st)

        if cfg['tprime']['run']:
            st_tp = run_tprime(cfg, run, ks_dir)
            bad = np.abs(st_tp - st_ni) > 1e-3
            print(f"TPrime (NI master) vs segmentwise: {bad.sum()} / {len(st)} spikes differ by >1 ms "
                  "(expected near trigger joins, where TPrime mis-pairs sync edges)")
            if cfg['sync']['method'] == 'tprime':
                st_ni = st_tp
        np.save(self.output().path, st_ni)


def run_tprime(cfg, run, ks_dir):
    """TPrime with the NI sync edges as -tostream (NI is the master clock)."""
    out = ks_dir / 'spike_times_ni_tprime.npy'
    cmd = [cfg['tprime']['path'],
           f"-syncperiod={cfg['sync']['period_s']}",
           f"-tostream={run.ni_sync_edges_path}",
           f"-fromstream=1,{run.imec_sync_edges_path}",
           f"-events=1,{ks_dir / 'spike_times_sec.npy'},{out}"]
    print('Running TPrime:', ' '.join(cmd))
    with open(run.dir / f'{run.run_g}_TPrime_ni_cmd.txt', 'w') as f:
        f.write(' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=str(run.dir))
    return np.load(out).ravel()


class ExportNPXSortEvents(NPXTask):
    """events.csv in the sort folder (stim and other NI digital events) for phy's EventAlignedView.

    Times are on the imec clock, like phy's spikes. Delete the file and rerun npx-sort to
    refresh it, e.g. after adding stim_bouts to the config."""

    def requires(self):
        return AlignSpikesToNI(config=self.config, session=self.session)

    def output(self):
        return luigi.LocalTarget(str(self.cfg.ks_dir(self.session) / 'events.csv'))

    def run(self):
        from .events import session_events_table
        cfg = self.cfg
        df = session_events_table(cfg, self.session, build_ni_clock(cfg.catgt_run(self.session)))
        path = self.output().path
        df.to_csv(path + '.partial', index=False)
        os.replace(path + '.partial', path)
        print("Wrote %d events to %s: %s" % (len(df), path, df.event.value_counts().to_dict()))


class SortSession(luigi.WrapperTask):
    config = luigi.Parameter()
    session = luigi.Parameter()

    def requires(self):
        return ExportNPXSortEvents(config=self.config, session=self.session)
