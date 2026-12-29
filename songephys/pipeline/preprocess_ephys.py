"""Ephys Data Pipeline

``luigi -m preprocess_ephys PreprocessSite --site-dir SITE_DIR``
"""

from collections import defaultdict
import os
import shutil
import time
import gc

from pathlib import Path
import torch
import luigi
import numpy as np
import matplotlib.pyplot as plt
from soundsig.sound import spectrogram
from soundsig.signal import bandpass_filter, resample
try:
    from suss.core import SpikeDataset
    import suss.io
except Exception as e:
    print("No Suss")

from .targets import YamlTarget
from ..format.io import load_yaml, save_yaml
from ..format.wav import AudioFile, MultiWavReader
from ..preprocess.ephys.filter import common_average_filter
from ..preprocess.ephys.detect import calculate_snippet_dimensions, extract_spikes
from ..preprocess.ephys.sort import sort, create_hierarchy

from .file_setup import Rhd2Wav, Rhd2Binary, SiteConfig, SessionConfig, SessionProjectConfig, SiteProjectConfig, DefineSessions,GenerateSingleSiteMemmap, GenerateSiteMemmaps, GenerateLFP, RemoteRawData
from .file_setup import DetectStimEvents, GenerateSingleSiteDigitalMemmap
from .pipeline_utils import SiteParameter, SessionParameter, get_session_sites, RemoteTask



class FilterEphys(luigi.Task):
    """Apply filters to sections of
    """
    session_dir = SessionParameter()

    def requires(self):
        return {
            "config": SessionConfig(self.session_dir),
            "project_config": SessionProjectConfig(self.session_dir),
            "wavs": Rhd2Wav(self.session_dir)
        }

    def output(self):
        raw_dir = os.path.join(self.session_dir, "raw")
        return luigi.LocalTarget(os.path.join(raw_dir, "ephys_filtered.wav"))

    def run(self):
        session_config = self.input()["config"].data()
        project_config = self.input()["project_config"].data()
        input_file = AudioFile(self.input()["wavs"]["ephys.wav"].path)
        output_file = AudioFile.create(
            self.output().path,
            samplerate=input_file.sampling_rate,
            channels=input_file.channels)

        try:
            common_average_filter(
                input_file,
                output_file,
                batch_size=65536,
                highpass_cutoff=project_config.get("HIGHPASS_CUTOFF",300.0),
                channel_groups=[np.arange(a, b) for a, b in session_config["filtering"]["ephys.wav"]],
            )
        except:
            output_file.close()
            os.remove(output_file.path)
            raise


class DetectSpikesOnElectrode(luigi.Task):
    session_dir = SessionParameter()
    electrode_idx = luigi.IntParameter()

    def requires(self):
        return {
            "config": SessionConfig(self.session_dir),
            "project_config": SessionProjectConfig(self.session_dir),
            "ephys": FilterEphys(self.session_dir)
        }

    def output(self):
        sorting_dir = os.path.join(self.session_dir, "spikes")
        if not os.path.exists(sorting_dir):
            os.makedirs(sorting_dir)

        return luigi.LocalTarget(os.path.join(sorting_dir, "spike_waveforms-e{}.pkl".format(self.electrode_idx)))

    def run(self):
        input_file = AudioFile(self.input()["ephys"].path)
        session_config = self.input()["config"].data()
        project_config = self.input()["project_config"].data()

        if self.electrode_idx >= input_file.channels:
            raise ValueError("Cannot read electrode {} on file {} with {} channels".format(self.electrode_idx, self.input().path, input_file.channels))

        # The code used to read the variable config.SPIKE_WIDTH
        # We have updated this to (1) have longer and asymmetric spike widths, and
        # (2) the spike snippet size must be set per site
        if "spike_sorting.seconds_before_peak" not in session_config:
            raise ValueError("Config variable spike_sorting.seconds_before_peak must be set")
        if "spike_sorting.seconds_after_peak" not in session_config:
            raise ValueError("Config variable spike_sorting.seconds_after_peak must be set")

        spike_cfg = project_config.get("SPIKE_SORTING",{})
        spikes = extract_spikes(
            input_file,
            channel=self.electrode_idx,
            # Compute threshold in 5 minute windows
            batch_size=int(input_file.sampling_rate * 60 * 5),
            threshold_std=spike_cfg.get('SPIKE_THRESHOLD_STD',4),
            t_pre=session_config.get("spike_sorting.seconds_before_peak", 0.0005),
            t_post=session_config.get("spike_sorting.seconds_after_peak", 0.0015),
            min_time_between_spikes=spike_cfg.get('MIN_SPIKE_THRESHOLD_SPACING',.0003),
            z_spike_limit=spike_cfg.get("Z_SPIKE_LIMIT")
        )

        spike_dataset = SpikeDataset(
            spikes["indices"] / input_file.sampling_rate,
            spikes["waveforms"],
            sample_rate=input_file.sampling_rate,
            labels=None
        )

        suss.io.save_pickle(
            self.output().path,
            spike_dataset
        )


class DetectSpikesInSession(luigi.Task):
    session_dir = SessionParameter()

    def requires(self):
        return FilterEphys(self.session_dir)

    def output(self):
        # A bit hacky -- to know what the output is going to be, this task
        # needs to know about how many ephys channels there are. However, this
        # method might be evaluated before the first file has even been downloaded
        # or the configuration file is even first set up!
        # TODO figure out a better fix here
        site_dirs, _, _ = get_session_sites(self.session_dir)
        if not len(site_dirs):
            return DetectSpikesOnElectrode(self.session_dir, 0).output()

        config_path = os.path.join(site_dirs[0], "site_config.yaml")
        if not os.path.exists(config_path):
            return DetectSpikesOnElectrode(self.session_dir, 0).output()

        session_config = load_yaml(config_path)
        if "wavmap" not in session_config:
            return DetectSpikesOnElectrode(self.session_dir, 0).output()

        channels = 0
        for k, idx in session_config["wavmap"]["ephys.wav"]:
            if isinstance(idx, int):
                channels += idx
            else:
                channels += idx[1] - idx[0]

        for ch in range(channels):
            yield DetectSpikesOnElectrode(self.session_dir, ch).output()

    def run(self):
        input_file = AudioFile(self.input().path)
        for channel in range(input_file.channels):
            yield DetectSpikesOnElectrode(session_dir=self.session_dir, electrode_idx=channel)



class CombineSiteSpikes(luigi.Task):
    """Merge together multiple sessions via offsets

    The sessions and relative offsets must be defined in a
    sessions.yaml file in the site directory.

    Outputs one suss.core.SpikeDataset per electrode channel, each
    combining the data from all sessions defined in the site config file.
    """

    site_dir = SiteParameter()

    def requires(self):
        return {
            "site_config": DefineSessions(self.site_dir),
            "project_config": SiteProjectConfig(self.site_dir)
        }

    def output(self):
        sorting_dir = os.path.join(self.site_dir, "spikes")
        if not os.path.exists(sorting_dir):
            os.makedirs(sorting_dir)

        # TODO: this relies on the project config already being created.
        project_cfg = SiteProjectConfig(self.site_dir).output().data()

        return dict(
            (e, luigi.LocalTarget(os.path.join(
                sorting_dir,
                "spike_waveforms-e{}.pkl".format(e))))
            for e in range(project_cfg["EPHYS"]["ELECTRODE_N"])
        )

    def run(self):
        site_config = self.input()["site_config"].data()
        session_offsets = [session["t"] for session in site_config["sessions"]]
        sessions_dir = os.path.join(os.path.dirname(os.path.dirname(self.site_dir)), "sessions")

        spike_results = []
        for session in site_config["sessions"]:
            detected = yield DetectSpikesInSession(os.path.join(sessions_dir, session["id"]))
            spike_results.append(list(detected))

        n_electrodes = len(list(spike_results[0]))

        for electrode_idx in range(n_electrodes):
            spike_datasets = [
                suss.io.read_pickle(spike_result[electrode_idx].path)
                for spike_result in spike_results
            ]

            # join together the spike times and waveforms
            # add the session start time to all times in each session
            spike_times = np.concatenate([
                data.times + offset
                for data, offset in zip(spike_datasets, session_offsets)
            ])
            waveforms = np.concatenate([data.waveforms for data in spike_datasets])
            new_dataset = SpikeDataset(
                spike_times,
                waveforms,
                sample_rate=spike_datasets[0].sample_rate
            )
            suss.io.save_pickle(self.output()[electrode_idx].path, new_dataset)
class MemmapDataset(object): #TODO maybe subclass np.ndarray
    """takes a list of memmap files and treats them as one long array."""
    def __init__(self, memmap_fns, offsets, nchannels, sample_rate, dtype=np.uint16, mode="r"):
        self.dtype = dtype
        self.mode = mode
        self.offsets = (np.asarray(offsets) * sample_rate).astype(int)
        # load the memmaps
        self.memmaps = []
        self.nchannels = nchannels
        self.nsamps = 0
        self.sample_rate = sample_rate
        for fn in memmap_fns:
            nsamps = os.path.getsize(fn) // (nchannels * dtype(0).itemsize)
            self.memmaps.append(np.memmap(fn, dtype=dtype, shape=(nsamps,nchannels), mode=mode))
            self.nsamps += nsamps

    def __len__(self):
        return self.nsamps
    @property
    def shape(self):
        return (self.nsamps,self.nchannels)

    def get(self, start, end, channels=None):
        if channels is None:
            channels = slice(None)
        else:
            channels = np.asarray(channels)
        # find the memmap that contains the start and end
        start_idx = np.searchsorted(self.offsets, start, side="right") - 1
        end_idx = np.searchsorted(self.offsets, end, side="right") - 1
        # get the start and end offsets
        start_offset = start - self.offsets[start_idx]
        end_offset = end - self.offsets[end_idx]
        # get the data
        data = []

        output = np.zeros((end-start,np.arange(self.nchannels)[channels].size),dtype=self.dtype)
        nsamps_read = 0
        for i in range(start_idx, end_idx+1):
            if i == start_idx:
                start = start_offset
            else:
                start = 0
            nsamps_this = self.memmaps[i].shape[0] - start
            if i == end_idx:
                end = end_offset
                nsamps_this = end-start
            else:
                end = None
                
            output[nsamps_read:nsamps_read+nsamps_this] = self.memmaps[i][start:end,channels]
            nsamps_read += nsamps_this
        return output


        
class SortSpikes(luigi.Task):
    """Run spike sorting code on a single channel

    This is the automated portion of the semi-automated spike sorting,
    that generates spike clusters to be manually joined in the next step.

    This is divided across channels because it takes a while and
    might be parallelizable?

    Inputs
    ------
    site_dir : str
        Path to site
    electrode : int
        Electrode id (i.e. 8-23) (not index!)

    Outputs a suss.core.ClusterDataset with clusters of clusters of spikes
    """

    site_dir = SiteParameter()
    electrode_idx = luigi.IntParameter()
    # add upgoing /  downgoing parameter?

    def requires(self):
        return {
            "spikes": CombineSiteSpikes(self.site_dir),
            "config": SiteConfig(self.site_dir)
        }

    def output(self):
        sorting_dir = os.path.join(self.site_dir, "sort_results")
        if not os.path.exists(sorting_dir):
            os.makedirs(sorting_dir)

        return luigi.LocalTarget(
            os.path.join(sorting_dir, "sorted-e{}.pkl".format(self.electrode_idx))
        )

    def run(self):
        site_config = self.input()["config"].data()
        dataset = suss.io.read_pickle(self.input()["spikes"][self.electrode_idx].path)

        _, _, _, _, _, peak_idx = calculate_snippet_dimensions(
            t_pre=site_config.get("spike_sorting.seconds_before_peak", 0.0005),
            t_post=site_config.get("spike_sorting.seconds_after_peak", 0.0015),
            sampling_rate=dataset.sample_rate
        )

        peaks = dataset.waveforms[:, peak_idx]
        times = dataset.times[peaks < 0]
        waveforms = dataset.waveforms[peaks < 0]
        t, w, l = sort(times, waveforms)
        result = create_hierarchy(t, w, l, 1000)
        suss.io.save_pickle(self.output().path, result)


class PrepareSorting(luigi.Task):
    """Placeholder to trigger automated spike sorting for on all channels
    """

    site_dir = SiteParameter()

    def requires(self):
        # TODO: this relies on the project config already being created.
        project_cfg = SiteProjectConfig(self.site_dir).output().data()        

        for elec in range(project_cfg["EPHYS"]["ELECTRODE_N"]):
            yield ManualSorting(site_dir=self.site_dir, electrode_idx=elec)

    def run(self):
        pass

    def complete(self):
        # TODO: this relies on the project config already being created.
        project_cfg = SiteProjectConfig(self.site_dir).output().data()        
        return np.all([ManualSorting(site_dir=self.site_dir, electrode_idx=elec).complete() for elec in range(project_cfg["EPHYS"]["ELECTRODE_N"])])

# class KiloSortSiteSetup(luigi.Task):
#     site_dir = SiteParameter()
#     def requires(self):
#         return {
#             "site_config": SiteConfig(self.site_dir),
#             "project_config": SiteProjectConfig(self.site_dir)
#         }
#     def output(self):
#         return luigi.LocalTarget(os.path.join(self.site_dir,'kilosort_output','params.py'))
#     def run(self):
#         site_config = self.input()["site_config"].data()
#         project_config = self.input()['project_config'].data()

#         csv_files=[f for f in site_config["filelist"]
#                        if f.endswith(".csv")]
#         rhd_files=[f for f in site_config["filelist"]
#                     if f.endswith(".rhd")]
#         # link the rhd files to the session folder

class KiloSortSorting(RemoteTask):
    site_dir = SiteParameter()
    def requires(self):
        return {
            "site_config": DefineSessions(self.site_dir),
            "project_config": SiteProjectConfig(self.site_dir),
            #"bin_arrays": GenerateSiteMemmaps(self.site_dir)
            "full_bin_array": GenerateSingleSiteMemmap(self.site_dir)
        }

    def output(self):
        return luigi.LocalTarget(os.path.join(self.site_dir,'kilosort_output','params.py'))


    def run(self):
        from pykilosort.io.probes import cambridge_neurotech_assy_236_h10, cambridge_neurotech_assy_236_P1, microprobes_16ch
        from pykilosort import run as kilosort_run
        from pathlib import Path

        probes = dict({
            "P1": cambridge_neurotech_assy_236_P1, # 4 shank
            "H10": cambridge_neurotech_assy_236_h10, # 2 shank 
            "M16": microprobes_16ch # microprobes with 16 wires
        })
        site_config = self.input()["site_config"].data()
        project_config = self.input()['project_config'].data()

        chan_names = [x[1] for x in site_config['bin_to_original_channels']['ephys.wav']]
        # # offsets of each session
        # session_offsets = [session["t"] for session in site_config["sessions"]]
        # # paths to npy files from base folder
        # session_npys = [session['raw_bin'] for session in site_config['sessions']]
        # sorted_npy_paths = [Path(x) for _,x in sorted(zip(session_offsets,session_npys))]
        bin_file = Path(self.input()['full_bin_array'].path)
        # can specify some channels are bad, should remove them from channel_names
        bad_chans = site_config.get('bad_channels',dict()).get('ephys.wav',dict()).get('RHD2000 amplifier channel',[])
        chan_names = np.array(chan_names)[~np.in1d(chan_names,bad_chans)]
        out_dir = os.path.join(self.site_dir,'kilosort_output')
        from ..preprocess.ephys.probes import get_probe_name
        probe_fun = probes[get_probe_name(site_config, project_config, default='H10')]
        kilosort_run(bin_file, dir_path=self.site_dir, output_dir=out_dir,
                     probe = probe_fun(chan_names = chan_names),
                     n_channels=len(chan_names),data_dtype='int16')


class KiloSort4Sorting(RemoteTask):
    kilosort_dir = luigi.Parameter(default='ks4_CAR')
    by_shank=luigi.BoolParameter(default=False)
    def requires(self):
        return {
            "full_bin_array": RemoteRawData(site_dir = self.site_dir)
        }

    def output(self):
        return luigi.LocalTarget(os.path.join(self.site_dir,self.kilosort_dir,'complete'))

    def run(self):
        import kilosort
        from kilosort import run_kilosort, DEFAULT_SETTINGS
        from pathlib import Path
        import json

        site_config = self.site_config
        project_config = self.project_config
        
        bin_file = Path(self.input()['full_bin_array']['bin'].path)
        bin_info = json.load(open(self.input()['full_bin_array']['info'].path,'r'))

        # site_config probe <- project EPHYS PROBE (see preprocess/ephys/probes.py)
        from ..preprocess.ephys.probes import load_site_probe, site_channels
        prb, _, _ = load_site_probe(site_config, project_config, default='H10')

        # keep only the probe sites that are in the binary (site_config recorded_channels,
        # minus bad_channels); chanMap becomes each site's column in the binary
        prb, intan_chans = site_channels(prb, site_config)
        good_chans = np.ones(prb['n_chan'], bool)

        print(prb['n_chan'], bin_info['num_channels'])
        if prb['n_chan'] != bin_info['num_channels']:
            raise ValueError("The probe has %d sites for this site but the binary has %d channels. "
                             "If only some channels were recorded, list them in site_config "
                             "recorded_channels." % (prb['n_chan'], bin_info['num_channels']))

        # channels that stay in the binary but are left out of the sort (Intan numbers), e.g.
        # isolated sites: far from any neighbour they whiten badly and flood spike detection
        sort_exclude = site_config.get('sort_exclude_channels') or []
        if sort_exclude:
            good_chans = ~np.isin(intan_chans, list(sort_exclude))
            prb['n_chan'] = int(good_chans.sum())
            print("Leaving %d channel(s) out of the sort (sort_exclude_channels): %s"
                  % ((~good_chans).sum(), sorted(int(c) for c in intan_chans[~good_chans])))

        # songephys defaults <- project KILOSORT <- site_config kilosort
        # (see songephys/preprocess/ephys/kilosort_settings.py)
        from ..preprocess.ephys.kilosort_settings import build_kilosort_settings, describe_overrides
        settings = build_kilosort_settings(
            kilosort.DEFAULT_SETTINGS, bin_info['num_channels'], prb['n_chan'],
            site_config=site_config, project_config=project_config)
        print("Kilosort settings that differ from Kilosort's defaults:\n  " +
              "\n  ".join(describe_overrides(kilosort.DEFAULT_SETTINGS, settings)))

        # # TODO if we keep running OOM then we should set kcoords to 1
        ks_output_dir =  os.path.dirname(self.output().path)
        if not self.by_shank:
            for key in ['kcoords','xc','yc','chanMap']:
                prb[key] = prb[key][good_chans]
            kilosort.run_kilosort(settings=settings, probe=prb, filename=bin_file, data_dtype='int16', results_dir=ks_output_dir)#, clear_cache=True)
        else:
            # lets do each shank individually
            for sh in np.unique(prb['kcoords']):
                prb_sh = dict()
                prb_kc = prb['kcoords']
                inds = np.logical_and(good_chans, prb_kc == sh)
                if not inds.any():
                    continue
                prb_sh['n_chan'] = int(inds.sum())
                settings = build_kilosort_settings(
                    kilosort.DEFAULT_SETTINGS, bin_info['num_channels'], prb_sh['n_chan'],
                    site_config=site_config, project_config=project_config)

                for key in ['kcoords','xc','yc','chanMap']:
                    prb_sh[key] = prb[key][inds]
                ks_output_dir_sh =  '%s/shank_%d'%(ks_output_dir,sh)
                if os.path.exists(os.path.join(ks_output_dir_sh,'cluster_group.tsv')):
                    print("shank %d already sorted"%sh)
                    continue
                os.makedirs(ks_output_dir_sh,exist_ok=True)
                ret = kilosort.run_kilosort(settings=settings, probe=prb_sh, filename=bin_file, data_dtype='int16', results_dir=ks_output_dir_sh, clear_cache=True)
                del ret 

                # clear gpu cache between kilosort runs
                gc.collect()
                torch.cuda.empty_cache()

        # save this file to indicate we have finished the sorting
        with self.output().open('w') as f:
            f.write('complete')


class ExportSortEvents(RemoteTask):
    """Write the site's task events next to a Kilosort sort, as events.csv

    One row per event (stim pulses with delivered/bout/polarity, and each named
    digital input: feedback, target, song, syllable with its code, ...), with
    time_s and sample in the same time base as the sort's spike_times. See
    songephys.postprocess.events_table. Also written into shank_* subfolders when
    the sort was run by shank. The phy EventAlignedView plugin reads this file.
    """
    kilosort_dir = luigi.Parameter(default='ks4_CAR')

    def requires(self):
        return {
            'sort': KiloSort4Sorting(site_dir=self.site_dir, kilosort_dir=self.kilosort_dir),
            'stim_events': DetectStimEvents(self.site_dir),
            'digital': GenerateSingleSiteDigitalMemmap(self.site_dir),
        }

    def output(self):
        return luigi.LocalTarget(os.path.join(self.site_dir, self.kilosort_dir, 'events.csv'))

    def run(self):
        import json
        from ..preprocess.ephys.stim_artifact import load_stim_events
        from ..postprocess.events_table import build_events_table, stim_bit_from_config
        site_config = self.site_config
        dig = self.input()['digital']
        info = json.load(open(dig['info'].path, 'r'))
        n, fs = int(info['num_samples']), float(info['sampling_rate'])
        if info['num_channels'] != 1:
            raise ValueError("ExportSortEvents expects the packed (1-column) digital memmap")
        dig_mm = np.memmap(dig['bin'].path, dtype='uint16', mode='r')
        stim_events = load_stim_events(self.input()['stim_events'].path)
        df = build_events_table(lambda a, b: dig_mm[a:b], n, fs, site_config, stim_events,
                                stim_bit_from_config(stim_events, site_config))
        ks_dir = os.path.dirname(self.output().path)
        targets = [self.output().path] + [
            os.path.join(ks_dir, d, 'events.csv') for d in sorted(os.listdir(ks_dir))
            if d.startswith('shank_') and os.path.isdir(os.path.join(ks_dir, d))]
        for path in targets[1:] + targets[:1]:          # the main file last (it marks completion)
            df.to_csv(path + '.partial', index=False)
            os.replace(path + '.partial', path)
        counts = df.event.value_counts().to_dict()
        print("Wrote %d events to %s: %s" % (len(df), self.output().path, counts))


class ManualSorting(luigi.Task):
    site_dir = SiteParameter()
    electrode_idx = luigi.IntParameter()

    def output(self):
        sorting_dir = os.path.join(self.site_dir, "manually_curated")
        if not os.path.exists(sorting_dir):
            os.makedirs(sorting_dir)

        return luigi.LocalTarget(os.path.join(
            sorting_dir,
            "curated-e{}.pkl".format(self.electrode_idx)
        ))

    def requires(self):
        return SortSpikes(
            site_dir=self.site_dir,
            electrode_idx=self.electrode_idx
        )

    def run(self):
        # Manual sorting here
        pass


class PreprocessSite(luigi.WrapperTask):
    """Preprocess ephys data for entire site
    """

    site_dir = SiteParameter()
    no_sort = luigi.BoolParameter()

    def requires(self):
        from .preprocess_sound import MergePlaybacksCSV
        if self.no_sort:
            return [
                DefineSessions(self.site_dir),
                MergePlaybacksCSV(self.site_dir),
                KiloSortSorting(self.site_dir)
                #CombineSiteSpikes(self.site_dir)
            ]
        return [
            DefineSessions(self.site_dir),
            MergePlaybacksCSV(self.site_dir),
            PrepareSorting(self.site_dir)
        ]

class PreprocessCommunicationSite( luigi.WrapperTask):
    site_dir = SiteParameter()

    def requires(self):
        return [
            DefineSessions(self.site_dir),
            KiloSortSorting(self.site_dir)
        ]
class PreprocessOperantSite( luigi.WrapperTask ):
    """Preprocess ephys data for entire site
    This will run additional tasks <TODO INSERT TASK NAMES>
    """

    site_dir = SiteParameter()
    no_sort = luigi.BoolParameter()
    kilosort = luigi.BoolParameter()

    def requires(self):
        from .preprocess_sound import MergeOperantCSV
        if self.no_sort:
            return [
                DefineSessions(self.site_dir),
                MergeOperantCSV(self.site_dir),
                #CombineSiteSpikes(self.site_dir)
            ]
        elif self.kilosort:
            return [
                DefineSessions(self.site_dir),
                MergeOperantCSV(self.site_dir),
                KiloSortSorting(self.site_dir)
            ]
        else:
            return [
                DefineSessions(self.site_dir),
                MergeOperantCSV(self.site_dir),
                PrepareSorting(self.site_dir)
            ]

