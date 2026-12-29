#!/usr/bin/env python
import os
import sys

# Thread limits must be set before numpy/scipy/torch/sklearn are imported (this
# module imports pandas, hence numpy, further down). See sortsinglesite.
if len(sys.argv) > 1 and sys.argv[1] == "sort-singlesite":
    os.environ.setdefault("OMP_NUM_THREADS", "7")

import pprint
import click


@click.group()
def cli():
    pass


@click.group()
def info():
    pass


@click.command("datadir")
def info_datadir():
    click.echo("data")

info.add_command(info_datadir)


@click.group()
def rhd():
    pass


@click.command("rhd-header")
@click.argument("filename", type=click.Path(exists=True))
def rhd_header(filename):
    from intanutil import read_header
    with open(filename, "rb") as fid:
        header = read_header.read_header(fid)
    click.echo(pprint.pformat(header, indent=4))


@click.command("wav-info")
@click.argument("filename", type=click.Path(exists=True))
def wav_info(filename):
    import soundfile
    with soundfile.SoundFile(filename, "r") as fid:
        info = {
            "sampling_rate": fid.samplerate,
            "frames": fid.frames,
            "channels": fid.channels
        }
    click.echo(pprint.pformat(info, indent=4))


@click.command()
@click.argument("filename", type=click.Path(exists=True))
def rhd2nix(filename):
    from intanutil import read_header
    with open(filename, "rb") as fid:
        header = read_header.read_header(fid)
    click.echo(pprint.pformat(header, indent=4))


class SiteConfigOption:
    def __init__(self, instructions, settings=None):
        self.instructions = instructions
        self.settings = settings

    def apply_to_config_dict(self, config):
        if self.settings is not None:
            config.update(self.settings)


_configs = (
    SiteConfigOption(
        instructions="None of the below",
    ),

    SiteConfigOption(
        instructions="16 channel, 1 mic",
        settings={
            "wavmap": {
                "ephys.wav": [["Amplifier", [0, 16]]],
                "mic.wav": [["Board ADC", 0]]
            },
            "filtering": {
                "ephys.wav": [[0, 16]],
                "mic.wav": [[0, 1]]
            }
        }
    ),

    SiteConfigOption(
        instructions="16 channel, 2 mic",
        settings={
            "wavmap": {
                "ephys.wav": [["Amplifier", [0, 16]]],
                "mic.wav": [["Board ADC", [0, 2]]]
            },
            "filtering": {
                "ephys.wav": [[0, 16]],
                "mic.wav": [[0, 2]]
            }
        }
    ),

    SiteConfigOption(
        instructions="32 channel, 1 mic",
        settings={
            "wavmap": {
                "ephys.wav": [["Amplifier", [0, 32]]],
                "mic.wav": [["Board ADC", 0]]
            },
            "filtering": {
                "ephys.wav": [[0, 32]],
                "mic.wav": [[0, 1]]
            }
        }
    ),

    SiteConfigOption(
        instructions="32 channel, 2 mic",
        settings={
            "wavmap": {
                "ephys.wav": [["Amplifier", [0, 32]]],
                "mic.wav": [["Board ADC", [0, 2]]]
            },
            "filtering": {
                "ephys.wav": [[0, 32]],
                "mic.wav": [[0, 1]]
            }
        }
    ),

    SiteConfigOption(
        instructions="32 channel, 3 mic (2+1)",
        settings={
            "wavmap": {
                "ephys.wav": [["Amplifier", [0, 32]]],
                "mic.wav": [["Board ADC", [0, 3]]]
            },
            "filtering": {
                "ephys.wav": [[0, 32]],
                "mic.wav": [[0, 2], [2, 3]]
            }
        }
    ),

    SiteConfigOption(
        instructions="2 subj [0-14 ephys][15 mic][16-30 ephys][31 mic], 3 mic",
        settings={
            "wavmap": {
                "ephys.wav": [["Amplifier", [0, 15]], ["Amplifier", [16, 31]]],
                "mic.wav": [["Amplifier", 15], ["Amplifier", 31], ["Board ADC", [0, 3]]],
            },
            "filtering": {
                "ephys.wav": [[0, 15], [15, 30]],
                "mic.wav": [[0, 2], [2, 5]],
            }
        }
    ),

    SiteConfigOption(
        instructions="2 subj [0-14 ephys][15 mic][16-30 ephys][31 mic], 3 mic, 6 motion",
        settings={
            "wavmap": {
                "ephys.wav": [["Amplifier", [0, 15]], ["Amplifier", [16, 31]]],
                "mic.wav": [["Amplifier", 15], ["Amplifier", 31], ["Board ADC", [0, 3]]],
                "motion.wav": [["AUX Input", [0, 6]]],
            },
            "filtering": {
                "ephys.wav": [[0, 15], [15, 30]],
                "mic.wav": [[0, 2], [2, 5]],
            }
        }
    ),

    SiteConfigOption(
        instructions="1 subj [0-14 ephys][15 mic], 3 mic",
        settings={
            "wavmap": {
                "ephys.wav": [["Amplifier", [0, 15]]],
                "mic.wav": [["Amplifier", 15], ["Board ADC", [0, 3]]],
            },
            "filtering": {
                "ephys.wav": [[0, 15]],
                "mic.wav": [[0, 1], [1, 4]],
            }
        }
    ),

    SiteConfigOption(
        instructions="1 subj [0-14 ephys][15 mic], 3 mic, 3 motion",
        settings={
            "wavmap": {
                "ephys.wav": [["Amplifier", [0, 15]]],
                "mic.wav": [["Amplifier", 15], ["Board ADC", [0, 3]]],
                "motion.wav": [["AUX Input", [0, 3]]],
            },
            "filtering": {
                "ephys.wav": [[0, 15]],
                "mic.wav": [[0, 1], [1, 4]],
            }
        }
    ),
)

@click.command("create-config")
@click.argument("experiment_name", type=click.Path())
# out_path defaults to pwd
@click.argument('data_dir', type=click.Path(), default=os.environ.get("DATA_DIR"))
@click.argument("out_path", type=click.Path(), default= os.getcwd())
def create_config(experiment_name, out_path, data_dir):
    from songephys.config import generate_config_file
    generate_config_file(experiment_name, out_path=out_path, data_dir=data_dir)

@click.command("create-remote-config")
@click.argument("remote_path", type=click.Path())
@click.argument("out_path", type=click.Path(), default="")
def create_remote_config(remote_path, out_path):
    from songephys.config import generate_remote_config
    if out_path == "":
        generate_remote_config(remote_path)
    else:
        generate_remote_config(remote_path, out_path)

@click.command("list-sites")
@click.argument("experiment_name", type=click.Path(), default=".")
def list_sites(experiment_name):
    from songephys.config import get_project_path
    import glob, os
    project_path = get_project_path(experiment_name)
    sites = glob.glob(os.path.join(project_path, "sites", "*/site_config.yaml"))
    for site in sites:
        click.echo(os.path.relpath(os.path.dirname(site), start = project_path))

@click.command("create-site")
@click.argument("site_dir", type=click.Path())
@click.option('--auto', is_flag=True)
@click.option('--ml', type=float, default=0)
@click.option('--depth', type=float,default=0)
@click.option('--bad_channels', type=str, default="")
def create_site(site_dir, auto, ml, depth, bad_channels):
    from songephys.format.download import downloaders
    from songephys.format.io import load_yaml, save_yaml
    import numpy as np

    if not os.path.exists(site_dir):
        os.makedirs(site_dir)

    project_config_path = os.path.join(site_dir.split("sites")[0], "project_config.yaml")
    if not os.path.exists(project_config_path):
        print("Project config not found at %s"%project_config_path)
        print("Please run `song create-config EXPERIMENT_NAME` for this Experiment")
        return
    project_config = load_yaml(project_config_path)


    config_path = os.path.join(site_dir, "site_config.yaml")

    if os.path.exists(config_path):
        if not click.confirm("{} already exists. Do you want to overwrite it?".format(config_path)):
            return

    valid_downloaders = list(downloaders.keys())
    if auto:
        click.echo("Auto mode, using local downloader")
        download_type = 'local'
    else:
        download_type = None
        while not download_type:
            download_type = input("Download Type [choose from: {}]: ".format(valid_downloaders))
            if download_type not in valid_downloaders:
                click.echo("Download type {} invalid. Choose from {}".format(download_type, valid_downloaders))
                download_type = None

    filelistpath = os.path.join(site_dir,'filelist.txt')
    click.echo(filelistpath)
    if not os.path.exists(filelistpath):
        if auto:
            click.echo("Auto mode, no filelist found, exiting")
            raise ValueError("Auto mode requires a filelist")
        click.echo("Type or paste all .rhd and .csv files for the site separated by line breaks\n"
        "To end recording Press Ctrl+d on Linux/Mac on Crtl+z on Windows")

        filelist = []
        try:
            while True:
                filelist.append(input())
        except EOFError:
            pass

        filelist = [line.strip() for line in filelist]
        filelist = [line for line in filelist if line.endswith("csv") or line.endswith("rhd")]
    else:
        print("Reading filelist from %s"%filelistpath)
        f = open(filelistpath,'r')
        filelist = [line.strip() for line in f.readlines()]
    click.echo("Have filelist {}".format(filelist))

    default_experiment_name = os.path.basename(site_dir).split("_")[0]
    if auto:
        experiment_name = default_experiment_name
    else:
        experiment_name = input("Experiment Name [default='{}']: ".format(default_experiment_name))
        experiment_name = experiment_name.strip() or default_experiment_name

    bcs = []
    if bad_channels != "":
        bcs = [int(x) for x in bad_channels.split(",")]
    config_data = {
        "download_type": download_type,
        "experiment_name": experiment_name,
        "filelist": filelist,
        "playback_mic_channels": None,
        "spike_sorting.seconds_before_peak": 0.0005,
        "spike_sorting.seconds_after_peak": 0.0015,
        "bad_channels": bcs
    }
    xml_check = [fn.endswith('settings.xml') for fn in filelist]
    if any(xml_check):
        xml_file = filelist[np.where(xml_check)[0][0]]
        if not os.path.isabs(xml_file):
            xml_file = os.path.join(project_config['LOCAL_RAW_FILES']['rhd_drive'],xml_file)
        print("Loading electrode config from %s" % xml_file)
        electrode_config = parse_settings_file(xml_file)

        chosen_config_option = SiteConfigOption(
                instructions="loaded from %s"%xml_file,
                settings={
                    "wavmap": {
                        "ephys.wav": [["RHD2000 amplifier channel", [0, len(electrode_config['Amplifier'])]]],
                        "mic.wav": [["USB board ADC input channel", [0, len(electrode_config['Analog'])]]],
                        "digital.wav": [["Digital Input", [0, len(electrode_config['Digital'])]]],
                        "motion.wav": [["RHD2000 auxiliary input channel", [0, len(electrode_config['AUX'])]]]
                    },
                    "filtering": {
                        "ephys.wav": [[0, len(electrode_config['Amplifier'])]],
                        "mic.wav": [[0, len(electrode_config['Analog'])]],
                    }
                }
            )
        if electrode_config['AmplifierOff']:
            # only part of the headstage was recorded: the probe map is cut down to these channels
            # (see preprocess/ephys/probes.py site_channels)
            ports = {c.split('-')[0] for c in electrode_config['AmplifierNative'] + electrode_config['AmplifierOff']}
            if ports != {'A'}:
                raise ValueError("Channels are switched off on a recording with ports %s; recorded_channels "
                                 "only supports port A" % sorted(ports))
            config_data['recorded_channels'] = [int(c.split('-')[1]) for c in electrode_config['AmplifierNative']]
            click.echo("%d amplifier channels were switched off in Intan (not recorded): %s" % (
                len(electrode_config['AmplifierOff']), ", ".join(electrode_config['AmplifierOff'])))
        config_data['digital_channel_names'] = electrode_config['Digital']
        config_data['digital_channel_bits'] = electrode_config['DigitalBits']
        config_data['analog_channel_names'] = electrode_config['Analog']

        # optional channels.csv in the recording folder with names/descriptions for each line
        channels_csv = os.path.join(os.path.dirname(xml_file), CHANNELS_FILENAME)
        if os.path.exists(channels_csv):
            print("Loading channel names from %s" % channels_csv)
            channel_metadata = load_channel_metadata(channels_csv)
            enabled_natives = set(electrode_config['DigitalNative'] + electrode_config['AnalogNative'])
            for native in channel_metadata:
                if native not in enabled_natives:
                    click.echo("WARNING: %s is in %s but is not enabled in %s" % (native, channels_csv, xml_file))
            config_data['digital_channel_names'] = apply_channel_metadata(
                electrode_config['DigitalNative'], electrode_config['Digital'], channel_metadata)
            config_data['analog_channel_names'] = apply_channel_metadata(
                electrode_config['AnalogNative'], electrode_config['Analog'], channel_metadata)
            config_data['channel_metadata'] = channel_metadata
            for native, name in zip(electrode_config['DigitalNative'] + electrode_config['AnalogNative'],
                                    config_data['digital_channel_names'] + config_data['analog_channel_names']):
                print("  %s -> %s" % (native, name))
        else:
            print("No %s found next to %s, using Intan channel names" % (CHANNELS_FILENAME, xml_file))
    else:
        if auto:
            click.echo("Auto mode, no settings file found, exiting")
            raise ValueError("Auto mode requires a settings file")
        options = list(enumerate(_configs))

        click.echo("Next, choose from a preset electrode configuration of ones we've used before.")
        for idx, option in options:
            click.echo("{}: {}".format(idx, option.instructions))

        valid_elec_configs = list(range(len(options)))
        elec_config = None
        while elec_config is None:
            elec_config = input("Preset electrode config [0-{}]:".format(len(options)))
            try:
                elec_config = int(elec_config)
            except:
                elec_config = None

            if elec_config not in valid_elec_configs:
                click.echo("Electrode config {} invalid. Choose from {}".format(elec_config, valid_elec_configs))
                elec_config = None

        chosen_config_option = _configs[elec_config]
    chosen_config_option.apply_to_config_dict(config_data)

    click.echo("Which microphone channel(s) would capture playback audio?")
    click.echo("Separate each with a comma or leave blank to use all.")
    click.echo("(this is only important if there are no digital codes for synchronizing playbacks to intan)")

    ch = 0
    if "wavmap" in config_data:
        for k, v in config_data["wavmap"]["mic.wav"]:
            if isinstance(v, list):
                for i in range(*v):
                    click.echo("{}: {} {}".format(ch, k, i))
                    ch += 1
            else:
                click.echo("{}: {} {}".format(ch, k, v))
                ch += 1

    if auto:
        playback_channels = [0]
    else:
        valid = False
        while valid is False:
            response = input("Mic channels with playback (separated by commas, default all): ")
            response = response.strip()

            if response == "":
                playback_channels = None
                valid = True
            else:
                try:
                    playback_channels = [int(x) for x in response.strip().split(",")]
                except:
                    click.echo("Invalid input")
                else:
                    valid = True

    config_data["playback_mic_channels"] = playback_channels

    if auto:
        if depth == 0:
            click.echo("Auto mode, you must set depth using --depth")
            raise ValueError("Auto mode requires a depth")

        config_data['depth_mm'] = depth
        click.echo("AP: %.2f mm ap from project_config"%project_config['EPHYS']['AP'])
        config_data['ap_mm'] = project_config['EPHYS']['AP']
        click.echo("ML: %.2f mm from project_config"%project_config['EPHYS']['ML'])
        config_data['ml_mm'] = project_config['EPHYS']['ML']
    else:
        response = input("What is the depth of this recording? (in mm) default %.2f"%depth)
        response = response.strip()
        if response == "":
            config_data['depth_mm'] = depth
        else:
            config_data['depth_mm'] = float(response)

        response = input("What is the medial-lateral position of this recording? (in mm)")
        response = response.strip()
        config_data['ml_mm'] = float(response)

        response = input("What is the anterior-posterior position of this recording? (in mm)")
        response = response.strip()
        config_data['ap_mm'] = float(response)


    click.echo("Okay. Saving {}".format(config_path))

    save_yaml(config_path, config_data)

    click.echo("Download files with 'song download-site {}'".format(site_dir))


@click.command("update-filelist")
@click.argument("site_dir", type=click.Path())
def update_filelist(site_dir):
    from songephys.format.download import downloaders
    from songephys.format.io import load_yaml, save_yaml

    if not os.path.exists(site_dir):
        os.makedirs(site_dir)


    config_path = os.path.join(site_dir, "site_config.yaml")

    if not os.path.exists(config_path):
        print("Site config not found at %s"%config_path)
        return
    config = load_yaml(config_path)

    filelistpath = os.path.join(site_dir,'filelist.txt')
    click.echo(filelistpath)
    if not os.path.exists(filelistpath):
        print("Filelist not found at %s"%filelistpath)
        return
    else:
        print("Reading filelist from %s"%filelistpath)
        f = open(filelistpath,'r')
        filelist = [line.strip() for line in f.readlines()]
    click.echo("Have filelist {}".format(filelist))

    config['filelist'] = filelist
    save_yaml(config_path, config)


@click.command("download-site")
@click.argument("site_dir", type=click.Path(exists=True))
def download_site(site_dir):
    import luigi
    from songephys.pipeline.file_setup import DownloadSite
    luigi.build([DownloadSite(site_dir=site_dir)], local_scheduler=True)


@click.command("gen-singlesite-files")
@click.argument("site_dir", type=click.Path(exists=True))
def gensinglesitefiles(site_dir):
    import luigi
    from songephys.pipeline.file_setup import GenerateSingleSiteFiles
    _check_tmax(site_dir)
    luigi.build([GenerateSingleSiteFiles(site_dir=site_dir)], local_scheduler=True)


def _check_tmax(site_dir):
    """Stop if the site has a tmax but outputs made before it are still around."""
    from songephys.format.io import load_yaml
    from songephys.pipeline.truncation import check_site_outputs_respect_tmax, get_site_tmax
    cfg_path = os.path.join(site_dir, "site_config.yaml")
    if not os.path.exists(cfg_path):
        return
    site_config = load_yaml(cfg_path)
    check_site_outputs_respect_tmax(site_dir, site_config)
    tmax = get_site_tmax(site_config)
    if tmax is not None:
        print("Site is truncated at tmax = %.3f s" % tmax)

@click.command("sort-singlesite")
@click.argument("site_dir", type=click.Path())
@click.option("-d", "--dir", "_dir", type=str, default="ks4_final")
def sortsinglesite(site_dir, _dir, **kwargs):
    # Kilosort's "universal templates from data" step runs scikit-learn KMeans; on
    # many-core Windows machines with the default OpenMP thread count this balloons
    # to >100 GB of memory and crashes (see MouseLand/Kilosort#866). The limit only
    # takes effect if set before numpy/torch/sklearn are imported, so it is set at
    # the top of this module when the command is sort-singlesite (this repeat only
    # covers other ways of calling the function). An existing value is respected.
    os.environ.setdefault("OMP_NUM_THREADS", "7")
    print("OMP_NUM_THREADS=%s" % os.environ["OMP_NUM_THREADS"])
    import luigi
    from songephys.pipeline.preprocess_ephys import ExportSortEvents
    if not os.path.exists(site_dir):
        os.makedirs(site_dir, exist_ok=True)
    _check_tmax(site_dir)
    # ExportSortEvents requires the sort (KiloSort4Sorting), then writes events.csv next to
    # it. On a sort that has already finished (its 'complete' file exists) Kilosort is
    # skipped and only events.csv is written.
    luigi.build([ExportSortEvents(site_dir=site_dir, kilosort_dir=_dir)], local_scheduler=True)

@click.command("gen-nwb")
@click.argument("site_dir", type=click.Path(exists=True))
@click.option("-a", "--add-spectrograms", is_flag=True)
def gennwb(site_dir, add_spectrograms):
    import luigi
    from songephys.pipeline.postprocess_stimuli import GenerateBaseNWB
    _check_tmax(site_dir)
    print("Generating NWB for site: {} with add_spectrograms: {}".format(site_dir, add_spectrograms))
    luigi.build([GenerateBaseNWB(site_dir=site_dir, add_spectrogram_info=add_spectrograms)], local_scheduler=True)


@click.command('add-ripples')
@click.argument("site_dir", type=click.Path(exists=True))
def add_ripples(site_dir):
    import luigi
    from songephys.pipeline.postprocess_ripples import AgglomerateRippleEventsNWB
    luigi.build([AgglomerateRippleEventsNWB(site_dir=site_dir)], local_scheduler=True)

@click.command('add-sorted-units')
@click.argument("site_dir", type=click.Path(exists=True))
@click.option("-d", "--dir", "_dir", type=str, default="ks4_indiv_shanks_tfd")
@click.option('--clear_old_units', is_flag=True)
def addsortedunits(site_dir,_dir,clear_old_units):
    import luigi
    from songephys.pipeline.nwb_utils import AddKilosortUnits, AddUnitValidIntervals, AddUnitWaveforms
    luigi.build([AddKilosortUnits(site_dir=site_dir, kilosort_dir=_dir,clear_old_units=clear_old_units),
                    AddUnitValidIntervals(site_dir=site_dir, kilosort_dir=_dir),
                    AddUnitWaveforms(site_dir=site_dir, kilosort_dir=_dir)], local_scheduler=True)

@click.command("add-hq-audio")
@click.argument("site_dir", type=click.Path(exists=True))
def add_hq_audio(site_dir):
    """Add FeedbackPlease's high-rate song audio (and its soundsep segments) to the site NWB"""
    import luigi
    from songephys.pipeline.hq_audio_task import AddHQAudioNWB
    _check_tmax(site_dir)
    luigi.build([AddHQAudioNWB(site_dir=site_dir)], local_scheduler=True)

@click.command("audio-only-nwb")
@click.argument("audio_dir", type=click.Path(exists=True))
@click.argument("nwb_path", type=click.Path())
@click.option("--description", default="FeedbackPlease audio only (no ephys)", help="session_description")
@click.option("--subject", default=None, help="subject_id, e.g. Turq48m")
@click.option("--notes-file", type=click.Path(exists=True), default=None, help="text file stored as the NWB notes")
@click.option("--soundsep-dir", default="auto",
              help="soundsep project of the WAVs (from FeedbackPlease 'Make soundsep project'); "
                   "default: <recording>/soundsep if present; 'none' = no segments")
def audio_only_nwb(audio_dir, nwb_path, description, subject, notes_file, soundsep_dir):
    """NWB from FeedbackPlease recordings alone (no Intan): audio_hq, its files table and the event log"""
    from songephys.pipeline import hq_audio
    notes = open(notes_file).read() if notes_file else None
    ss = None if str(soundsep_dir).lower() == "none" else soundsep_dir
    files, ttl, _, t_ref, n_seg = hq_audio.make_audio_only_nwb(audio_dir, nwb_path, description, subject, notes,
                                                              soundsep_dir=ss)
    on = files[files.in_recording]
    print("%s: time 0 = %s; %d of %d WAVs on disk (%.0f min of song); %d segments; ttl_events: %s" % (
        nwb_path, t_ref, len(on), len(files), (on.stop_time - on.start_time).sum() / 60, n_seg,
        dict(ttl.name.value_counts())))

@click.command("add-soundsep-segments")
@click.argument("nwb_path", type=click.Path(exists=True))
@click.argument("soundsep_dir", type=click.Path(exists=True))
@click.option("--soundsep-channel", default="0",
              help="channel of acquisition/audio (audio_hq if none) for intervals/soundsep_segments; 'none' = don't write it")
def add_soundsep_segments(nwb_path, soundsep_dir, soundsep_channel):
    """Add a soundsep project's segments to an NWB that already has audio_hq (no audio rewrite)"""
    from songephys.pipeline import hq_audio
    ch = None if str(soundsep_channel).lower() == "none" else int(soundsep_channel)
    n, n_dup, n_all, viewed = hq_audio.add_soundsep_segments(nwb_path, soundsep_dir, soundsep_channel=ch)
    print("%s: %d of %d segments written to intervals/audio_hq_segments (%d pre-roll duplicates merged); "
          "soundsep view %s" % (nwb_path, n, n_all, n_dup, "written" if viewed else "not written"))

@click.command("run-pipeline-job")
@click.argument("module")
@click.argument("job_name")
@click.argument("site_dir", type=click.Path(exists=True))
def runpipelinejob(module, job_name, site_dir):
    import luigi, importlib, songephys
    module = importlib.import_module("songephys.pipeline.%s"%module)
    job = eval('module.%s'%job_name)
    luigi.build([job(site_dir=site_dir)], local_scheduler=True)


@click.command(help="Run unittests")
@click.option("-d", "--dir", "_dir", type=str, default="tests/")
@click.option("-v", "--verbose", type=int, default=1)
def unittest(_dir, verbose):
    import unittest

    if os.path.isdir(_dir):
        testsuite = unittest.TestLoader().discover(_dir)
    else:
        testsuite = unittest.TestLoader().loadTestsFromName(_dir)
    unittest.TextTestRunner(verbosity=verbose).run(testsuite)


import datetime
import pandas as pd
import glob

def get_start_end(rhd_file):
    from songephys.format.intan_dat import (
        is_intan_dat_path, recording_name, read_rhd_header, get_dat_num_samples)
    date_string = recording_name(rhd_file).split('__')[-1]
    start_time = datetime.datetime.strptime(date_string, "%y%m%d_%H%M%S")
    if is_intan_dat_path(rhd_file):
        # one-file-per-signal-type recording (info.rhd + *.dat)
        fs = read_rhd_header(rhd_file)['sample_rate']
        n_samples = get_dat_num_samples(rhd_file)
    else:
        from neo.rawio import IntanRawIO
        in_io = IntanRawIO(rhd_file,ignore_integrity_checks=True)
        in_io._parse_header()
        fs = 30000
        n_samples = in_io._max_sigs_length
    end = start_time + datetime.timedelta(seconds=int(n_samples/fs + 1))
    return (start_time, end)

def get_recording_start_end(rhd_folder, base_folder):
    # either a folder of .rhd files, or a "one file per signal type" folder
    # with info.rhd + .dat files (in which case info.rhd is the only .rhd)
    rhds = glob.glob(os.path.join(base_folder,rhd_folder,"*.rhd"))
    rhds_trunc = ['/'.join([rhd_folder,os.path.basename(x)]) for x in rhds]
    rec_start = None
    rec_end = None
    for rhd in rhds:
        s,e = get_start_end(rhd)
        if rec_start is None or s < rec_start:
            rec_start = s
        if rec_end is None or e > rec_end:
            rec_end = e
    return rec_start, rec_end, rhds_trunc

def get_pyop_start_end(trialdata_csv):
    date_string = trialdata_csv.split('_')[-2]
    start_time = datetime.datetime.strptime(date_string, "%Y%m%d%H%M%S")
    df = pd.read_csv(trialdata_csv)
    if len(df) == 0:
        return None
    end_time = datetime.datetime.fromisoformat(df['time'].iloc[-1])
    return start_time, end_time


@click.command("gen-filelists")
@click.argument("data_dir", type=click.Path(), default=os.getcwd())
def gen_filelists(data_dir=None):
    if data_dir is None:
        data_dir = os.getcwd()
    if not os.path.exists(data_dir):
        print("Data directory %s does not exist"%data_dir)
        return
    bird = os.path.basename(data_dir)
    rhd_start= "%s__"%bird
    rhd_folders = [os.path.basename(x) for x in glob.glob(os.path.join(data_dir,rhd_start+"*"))]

    operant_csvs = glob.glob(os.path.join(data_dir,'OperantExperiments','*_trialdata.csv'))
    playback_csvs = glob.glob(os.path.join(data_dir,'PlaybackExperiments','*_trialdata.csv'))

    experiments = dict()
    unused_csvs = []
    for rhd_folder in rhd_folders:
        st,end,rhds = get_recording_start_end(rhd_folder,data_dir)
        experiments[rhd_folder] = dict()
        experiments[rhd_folder]['start'] = st
        experiments[rhd_folder]['end'] = end
        experiments[rhd_folder]['rhds'] = rhds
        experiments[rhd_folder]['operant'] = []
        experiments[rhd_folder]['playback'] = []
        experiments[rhd_folder]['settings'] = '/'.join([rhd_folder,'settings.xml'])
        print("Recording %s"%rhd_folder)
        print("Start: %s"%st)
        print("End: %s"%end)

    for csv in operant_csvs:
        ret = get_pyop_start_end(csv)
        if ret is None:
            continue
        s,e = ret
        added = False
        for exp in experiments:
            if s > experiments[exp]['start'] and s < experiments[exp]['end']:
                experiments[exp]['operant'].append('/'.join(['OperantExperiments',os.path.basename(csv).split('_trialdata')[0]]))
                added=True
                break
        if not added:
            unused_csvs.append([csv,e-s])
    for csv in playback_csvs:
        ret = get_pyop_start_end(csv)
        if ret is None:
            continue
        s,e = ret
        added=False
        for exp in experiments:
            if s > experiments[exp]['start'] and e < experiments[exp]['end']:
                experiments[exp]['playback'].append('/'.join(['PlaybackExperiments',os.path.basename(csv).split('_trialdata')[0]]))
                added=True
                break
        if not added:
            unused_csvs.append([csv,e-s])
    if len(unused_csvs) > 0:
        print("-----------------------")
        print("There are unused csvs, this is usually fine, but you want to make sure they are not important")
        print("Unused csvs:")
        for csv, dur in unused_csvs:
            print("%s \t Duration: %s"%(csv, dur))
        print("-----------------------")

    for experiment in experiments:
        lines = []
        lines.append(experiments[experiment]['settings'])
        lines.extend(experiments[experiment]['rhds'])
        for pyop in experiments[experiment]['playback'] + experiments[experiment]['operant']:
            lines.append(pyop+'_trialdata.csv')
            lines.append(pyop+'_events.log')
            lines.append(pyop+'_config.yaml')
        os.makedirs(os.path.join(data_dir,'filelists'),exist_ok=True)
        with open(os.path.join(data_dir,'filelists','%s.txt'%experiment),'w') as f:
            for line in lines:
                f.write(line+'\n')
        print(experiment)


def parse_settings_file(settings_path):
    import xml.etree.ElementTree as ET
    tree = ET.parse(settings_path)
    enabled_channels = dict({
        "Amplifier":[],
        "Analog": [],
        "Digital": [],
        "AUX": []
    })
    # bit of each enabled digital input in the packed digital word (DIGITAL-IN-09 -> bit 8)
    digital_bits = []
    # Intan native names (e.g. ANALOG-IN-2, DIGITAL-IN-09), parallel to "Analog"/"Digital"
    native_names = {"Analog": [], "Digital": []}
    # amplifier channels: native names of the recorded ones, and of the ones switched off in Intan
    amp_native, amp_off = [], []
    for child in tree.getroot():
        if child.tag == "SignalGroup":
            if child.attrib['Prefix'] in ['A','B','C','D']:
                for chan in child:
                    native = chan.attrib.get('NativeChannelName', chan.attrib['CustomChannelName'])
                    if chan.attrib['Enabled'] == 'True':
                        name = chan.attrib['CustomChannelName']
                        if 'AUX' in name:
                            enabled_channels['AUX'].append(name)
                        else:
                            enabled_channels['Amplifier'].append(name)
                            amp_native.append(native)
                    elif native.split('-')[-1].isdigit():      # not AUX / VDD
                        amp_off.append(native)
                continue
            elif child.attrib['Prefix'] == 'ANALOG-IN':
                for chan in child:
                    if chan.attrib['Enabled'] == 'True':
                        enabled_channels['Analog'].append(chan.attrib['CustomChannelName'])
                        native_names['Analog'].append(chan.attrib.get('NativeChannelName', chan.attrib['CustomChannelName']))
                continue
            elif child.attrib['Prefix'] == 'DIGITAL-IN':
                for chan in child:
                    if chan.attrib['Enabled'] == 'True':
                        enabled_channels['Digital'].append(chan.attrib['CustomChannelName'])
                        native_name = chan.attrib.get('NativeChannelName', chan.attrib['CustomChannelName'])
                        native_names['Digital'].append(native_name)
                        digital_bits.append(int(native_name.split('-')[-1]) - 1)
                continue
            elif child.attrib['Prefix'] == 'DIGITAL-OUT':
                continue
    for chan_type in enabled_channels.keys():
        print("Number of %s channels:\t %d"%(chan_type,len(enabled_channels[chan_type])))
    print(enabled_channels)
    enabled_channels['DigitalBits'] = digital_bits
    enabled_channels['AmplifierNative'] = amp_native
    enabled_channels['AmplifierOff'] = amp_off
    enabled_channels['AnalogNative'] = native_names['Analog']
    enabled_channels['DigitalNative'] = native_names['Digital']
    return enabled_channels


CHANNELS_FILENAME = "channels.csv"

def load_channel_metadata(channels_csv):
    """Read a recording's channels.csv, keyed by Intan native channel name

    channels.csv lives in the recording folder (next to settings.xml / info.rhd)
    and has the columns: intan_channel,name,type,ni_line,description
    where intan_channel is the Intan native name, e.g. ANALOG-IN-2 or DIGITAL-IN-09.
    Returns {native_name: {"name": ..., "type": ..., "ni_line": ..., "description": ...}}
    """
    import csv
    metadata = dict()
    # utf-8-sig so files saved from Excel (with a BOM) still work
    with open(channels_csv, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            row = {(k or '').strip().lower(): (v or '').strip() for k, v in row.items()}
            native = row.get('intan_channel', '').upper()
            if not native:
                continue
            if native in metadata:
                raise ValueError("%s is listed twice in %s" % (native, channels_csv))
            metadata[native] = {k: row.get(k, '') for k in ['name', 'type', 'ni_line', 'description']}
    return metadata


def apply_channel_metadata(native_names, current_names, metadata):
    """Replace channel names with the names from channels.csv where one is given"""
    names = []
    for native, current in zip(native_names, current_names):
        name = metadata.get(native.upper(), {}).get('name', '')
        names.append(name if name else current)
    return names

@click.command("read-rhd-settings")
@click.argument("settings_path")
def read_rhd_settings(settings_path):
    parse_settings_file(settings_path)


# ---------------------------------------------------------------------------
# Neuropixels (SpikeGLX): one bird config per bird, one NWB per session
# ---------------------------------------------------------------------------

def _npx_sessions(config, sessions):
    from songephys.npx.config import BirdConfig
    return list(sessions) if sessions else BirdConfig(config).sessions


@click.command("npx-sort", help="Run CatGT, Kilosort 4 and NI-clock alignment for Neuropixels sessions in a bird config")
@click.argument("config", type=click.Path(exists=True))
@click.option("-s", "--session", "sessions", multiple=True, help="session(s) in the config (default: all)")
def npx_sort(config, sessions):
    import luigi
    from songephys.npx.sort import SortSession
    config = os.path.abspath(config)
    luigi.build([SortSession(config=config, session=s) for s in _npx_sessions(config, sessions)], local_scheduler=True)


@click.command("npx-gen-nwb", help="Build NWB files (NI signals, syllables, NCAF, units) for Neuropixels sessions")
@click.argument("config", type=click.Path(exists=True))
@click.option("-s", "--session", "sessions", multiple=True, help="session(s) in the config (default: all)")
@click.option("--no-units", is_flag=True, help="skip adding sorted units (and the NCAF tables, which link to units)")
def npx_gen_nwb(config, sessions, no_units):
    import luigi
    from songephys.npx.nwb import GenerateNPXNWB, AddNPXSortedUnits
    config = os.path.abspath(config)
    tasks = []
    for s in _npx_sessions(config, sessions):
        tasks.append(GenerateNPXNWB(config=config, session=s))
        if not no_units:
            tasks.append(AddNPXSortedUnits(config=config, session=s))
    luigi.build(tasks, local_scheduler=True)


@click.command("npx-add-units", help="Add (or replace) sorted units in existing Neuropixels NWB files")
@click.argument("config", type=click.Path(exists=True))
@click.option("-s", "--session", "sessions", multiple=True, help="session(s) in the config (default: all)")
@click.option("--clear-old-units", is_flag=True, help="remove existing units, waveforms, unit intervals and NCAF tables first")
def npx_add_units(config, sessions, clear_old_units):
    import luigi
    from songephys.npx.config import BirdConfig
    from songephys.npx.nwb import AddNPXSortedUnits, clear_units
    config = os.path.abspath(config)
    cfg = BirdConfig(config)
    sessions = _npx_sessions(config, sessions)
    if clear_old_units:
        for s in sessions:
            if os.path.exists(cfg.nwb_path(s)):
                clear_units(str(cfg.nwb_path(s)))
    luigi.build([AddNPXSortedUnits(config=config, session=s) for s in sessions], local_scheduler=True)


@click.command("auto-curate", help="Suggest good/mua/noise labels, merges and splits for an uncurated Kilosort 4 "
                                   "sort and write them as phy columns (cluster_claude_label/action/note.tsv)")
@click.argument("site_dir", type=click.Path(exists=True))
@click.option("-d", "--dir", "_dir", type=str, default="ks4_final", help="Kilosort folder in the site (or a full path)")
@click.option("--overwrite", is_flag=True, help="replace existing cluster_claude_*.tsv (old ones are moved into claude_qc/old_<time>/)")
@click.option("--dry-run", is_flag=True, help="write claude_qc/ (metrics, report) but not the phy columns")
@click.option("--reuse-metrics", is_flag=True, help="reuse claude_qc/metrics.csv and waveforms.npz instead of reading the binary again")
@click.option("--no-sheets", is_flag=True, help="skip the contact-sheet PNGs")
@click.option("--templates", is_flag=True, help="sort already curated in phy: label Kilosort's original clusters into "
                                                "claude_qc_templates/ (report only, no phy columns)")
@click.option("-o", "--out-dir", type=click.Path(), default=None, help="put the metrics, sheets and report here instead of "
                                                                      "claude_qc/ in the Kilosort folder")
def auto_curate_cmd(site_dir, _dir, overwrite, dry_run, reuse_metrics, no_sheets, templates, out_dir):
    from songephys.postprocess.auto_curate import auto_curate
    ks_dir = os.path.normpath(_dir if os.path.isabs(_dir) else os.path.join(site_dir, _dir))
    if not os.path.isdir(ks_dir):
        raise click.ClickException(f"No Kilosort folder at {ks_dir} (set it with -d)")
    try:
        auto_curate(ks_dir, write_phy=not (dry_run or templates), overwrite=overwrite, reuse_metrics=reuse_metrics,
                    sheets=not no_sheets, ids='templates' if templates else 'clusters', out_dir=out_dir)
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        raise click.ClickException(str(e))


#################################
### Dataset tracker (datasets) ###
#################################

_STATUS_COLORS = {'ok': 'green', 'n/a': 'bright_black', 'no': 'red', 'part': 'yellow',
                  '?': 'magenta', 'nas': 'cyan', 'MISSING': 'bright_red'}
_STAGE_HEADERS = {'nwb_backup': 'nwb_bk'}


@click.group("datasets", help="Track every recording through raw -> NAS backup -> sorting -> NWB")
@click.option("--tracker", type=click.Path(), envvar="SONGEPHYS_TRACKER", show_envvar=True,
              default=None, help="tracker.yaml (default ~/.songephys/tracker.yaml)")
@click.pass_context
def datasets(ctx, tracker):
    from songephys import tracker as trk
    ctx.obj = os.path.abspath(tracker) if tracker else str(trk.DEFAULT_TRACKER)


def _need_tracker(path):
    if not os.path.exists(path):
        raise click.ClickException(f"No tracker at {path}. Create one with `song datasets init`, "
                                   "or point --tracker / SONGEPHYS_TRACKER at yours.")


def _print_table(rows, last_scan=None):
    from songephys import tracker as trk
    if not rows:
        click.echo("No recordings match.")
        return
    cols = ['id', 'date', 'kind', 'size'] + trk.STAGES + ['next']
    head = {c: _STAGE_HEADERS.get(c, c) for c in cols}
    cells = []
    for r in rows:
        c = dict(r, size=trk.fmt_size(float(r['size_gb']) * 1024 ** 3))
        cells.append(c)
    width = {c: max(len(head[c]), *(len(str(x[c])) for x in cells)) for c in cols}
    width['id'] = min(width['id'], 48)

    def fmt(c, v):
        v = str(v)
        if c == 'id' and len(v) > width['id']:
            v = v[:width['id'] - 1] + '~'
        s = v.ljust(width[c])
        if c in trk.STAGES:
            return click.style(s, fg=_STATUS_COLORS.get(v))
        if c == 'next':
            return click.style(s, bold=v != 'done', fg='green' if v == 'done' else None)
        return s

    header = '  '.join(head[c].ljust(width[c]) for c in cols)
    group = None
    for r in cells:
        if r['group'] != group:
            group = r['group']
            click.echo()
            click.secho(group, bold=True, underline=True)
            click.echo(click.style(header, dim=True))
        click.echo('  '.join(fmt(c, r[c]) for c in cols))
    click.echo()
    counts = {}
    for r in cells:
        counts[r['next']] = counts.get(r['next'], 0) + 1
    order = trk.STAGES + ['done']
    summary = ', '.join(f"{counts[k]} need {k}" if k != 'done' else f"{counts[k]} done"
                        for k in order if k in counts)
    total = trk.fmt_size(sum(float(r['size_gb']) for r in cells) * 1024 ** 3)
    click.echo(f"{len(cells)} recordings ({total}): {summary}")
    if last_scan:
        click.secho(f"last scan {last_scan}  (`song datasets scan` to refresh)", dim=True)


def _filter_rows(rows, group, kind, need, ids=()):
    out = []
    for r in rows:
        if group and group.lower() not in r['group'].lower() and group.lower() not in r['id'].lower():
            continue
        if kind and r['kind'] != kind:
            continue
        if need and r[need] in ('ok', 'n/a'):
            continue
        if ids and not any(_id_match(r, i) for i in ids):
            continue
        out.append(r)
    return out


def _id_match(row, pattern):
    import fnmatch
    return row['id'] == pattern or fnmatch.fnmatchcase(row['id'], pattern)


_FILTERS = [
    click.option("-g", "--group", default=None, help="only groups/ids containing this text, e.g. Turq48m"),
    click.option("-k", "--kind", type=click.Choice(['intan', 'spikeglx', 'feedbackplease']), default=None),
    click.option("-n", "--need", type=click.Choice(['raw', 'backup', 'site', 'sorted', 'curated', 'nwb',
                                                    'units', 'nwb_backup']), default=None,
                 help="only recordings where this stage is not done"),
]


def _with_filters(f):
    for opt in reversed(_FILTERS):
        f = opt(f)
    return f


@click.command("init", help="Write a tracker.yaml to fill in (roots, NAS mirror)")
@click.option("--raw", "raw_roots", multiple=True, required=True, help="raw data root, e.g. E:\\Ephys (repeatable)")
@click.option("--analysis", "analysis_roots", multiple=True, required=True, help="analysis root holding sites")
@click.option("--nas", default=None, help="NAS folder mirroring the local drive, e.g. \\\\UGREEN\\lab")
@click.pass_obj
def datasets_init(tracker, raw_roots, analysis_roots, nas):
    from songephys import tracker as trk
    try:
        p = trk.write_template(tracker, raw_roots, analysis_roots, nas)
    except FileExistsError as e:
        raise click.ClickException(str(e))
    click.echo(f"Wrote {p}. Check nas_mirror, then run `song datasets scan`.")
    if p != trk.DEFAULT_TRACKER:
        click.echo(f"Set SONGEPHYS_TRACKER={p} so the other commands find it.")


@click.command("scan", help="Rescan disks and the NAS, save the status, and print it")
@click.option("--no-units", is_flag=True, help="don't open NWB files to check for a units table")
@_with_filters
@click.pass_obj
def datasets_scan(tracker, no_units, group, kind, need):
    from songephys import tracker as trk
    _need_tracker(tracker)
    recs, sites, state = trk.scan(tracker, check_units=not no_units,
                                  progress=lambda m: click.secho(m, dim=True, err=True))
    bad = [s for s in sites if s.error]
    for s in bad:
        click.secho(f"warning: could not read {s.path}\\site_config.yaml: {s.error}", fg='yellow', err=True)
    unlinked = [s for s in sites if not s.error and not any(s in r.sites for r in recs)]
    if unlinked:
        click.secho(f"{len(unlinked)} site(s) not linked to any recording: "
                    + ', '.join(s.name for s in unlinked), fg='yellow', err=True)
    _print_table(_filter_rows(trk.rows(recs, state), group, kind, need))
    click.secho(f"saved {trk.csv_path(tracker)}", dim=True)


@click.command("status", help="Print the status from the last scan (fast; no disk access)")
@_with_filters
@click.pass_obj
def datasets_status(tracker, group, kind, need):
    from songephys import tracker as trk
    _need_tracker(tracker)
    rows = trk.load_csv(tracker)
    if rows is None:
        raise click.ClickException("No scan yet: run `song datasets scan`.")
    _print_table(_filter_rows(rows, group, kind, need), trk.load_state(tracker).get('last_scan'))


@click.command("show", help="Everything known about one recording (id or glob)")
@click.argument("ids", nargs=-1, required=True)
@click.pass_obj
def datasets_show(tracker, ids):
    from songephys import tracker as trk
    _need_tracker(tracker)
    rows = trk.load_csv(tracker) or []
    state = trk.load_state(tracker)
    hits = _filter_rows(rows, None, None, None, ids)
    if not hits:
        raise click.ClickException(f"No recording matches {' '.join(ids)}")
    for r in hits:
        s = state['recordings'].get(r['id'], {})
        click.echo()
        click.secho(f"{r['id']}  ({r['kind']}, {r['date'] or 'no date'})", bold=True)
        click.echo(f"  local   {r['path']}")
        click.echo(f"  NAS     {r['nas_path'] or '-'}")
        click.echo(f"  size    {r['size_gb']} GB in {r['n_files']} files")
        click.echo(f"  sites   {r['sites'] or '-'}")
        click.echo(f"  sorts   {r.get('sorts') or '-'}")
        click.echo(f"  NWBs    {r.get('nwb_files') or '-'}")
        for st in trk.STAGES:
            when = s.get('done', {}).get(st)
            extra = r['backup_detail'] if st == 'backup' else ''
            click.echo(f"  {st:<10} " + click.style(f"{r[st]:<5}", fg=_STATUS_COLORS.get(r[st]))
                       + (f" since {when}" if when else '') + (f"  {extra}" if extra else ''))
        v = s.get('verified')
        if v:
            click.echo(f"  verified {v['date']}: {'OK' if v['ok'] else 'FAILED'} ({v['n_files']} files, blake2b)")
            for b in v.get('bad', []):
                click.secho(f"           {b}", fg='red')
        click.echo(f"  next    {r['next']}")
        click.echo(f"  first seen {s.get('first_seen', '?')}, last seen locally {s.get('last_seen_local', '-')}")
        if r['notes']:
            click.echo(f"  notes   {r['notes']}")


@click.command("backup", help="Copy recordings to the NAS mirror (robocopy/rsync; never deletes on the NAS)")
@click.argument("ids", nargs=-1)
@click.option("--all-pending", is_flag=True, help="every recording whose backup is not 'ok'")
@click.option("-g", "--group", default=None, help="limit to groups/ids containing this text")
@click.option("--dry-run", is_flag=True, help="print the copy commands only")
@click.option("-y", "--yes", is_flag=True, help="don't ask for confirmation")
@click.pass_obj
def datasets_backup(tracker, ids, all_pending, group, dry_run, yes):
    from songephys import tracker as trk
    _need_tracker(tracker)
    if not ids and not all_pending:
        raise click.UsageError("Give recording ids, or --all-pending")
    rows = trk.load_csv(tracker)
    if rows is None:
        raise click.ClickException("No scan yet: run `song datasets scan`.")
    todo = _filter_rows(rows, group, None, 'backup' if all_pending else None, ids)
    todo = [r for r in todo if r['raw'] == 'ok']
    todo = [r for r in todo if r['backup'] != 'ok' or ids]
    if not todo:
        click.echo("Nothing to back up.")
        return
    no_nas = [r for r in todo if not r['nas_path']]
    if no_nas:
        raise click.ClickException("Not under any nas_mirror folder: " + ', '.join(r['id'] for r in no_nas))
    total = sum(float(r['size_gb']) for r in todo)
    for r in todo:
        click.echo(f"  {r['id']}  ({r['size_gb']} GB, backup={r['backup']})\n    {r['path']}\n -> {r['nas_path']}")
        if dry_run:
            click.echo("    " + ' '.join(f'"{a}"' if ' ' in a else a for a in trk.backup_command(r['path'], r['nas_path'])))
    if dry_run:
        return
    if not yes:
        click.confirm(f"Copy {len(todo)} recording(s), {total:.1f} GB, to the NAS?", abort=True)
    failed = []
    for r in todo:
        click.secho(f"\n== {r['id']}", bold=True)
        try:
            trk.run_backup(r['path'], r['nas_path'])
        except Exception as e:
            click.secho(str(e), fg='red')
            failed.append(r['id'])
    click.echo("\nRescanning...")
    recs, _, state = trk.scan(tracker)
    done = {r['id']: r for r in _filter_rows(trk.rows(recs, state), None, None, None, [t['id'] for t in todo])}
    for t in todo:
        r = done.get(t['id'])
        click.echo(f"  {t['id']}: backup " + (click.style(r['backup'], fg=_STATUS_COLORS.get(r['backup']))
                                               + f"  {r['backup_detail']}" if r else '?'))
    if failed:
        raise click.ClickException("Copy failed for: " + ', '.join(failed))


@click.command("verify", help="Hash every file of recordings and their NAS copies (slow; reads everything)")
@click.argument("ids", nargs=-1, required=True)
@click.pass_obj
def datasets_verify(tracker, ids):
    import time
    from songephys import tracker as trk
    _need_tracker(tracker)
    rows = _filter_rows(trk.load_csv(tracker) or [], None, None, None, ids)
    if not rows:
        raise click.ClickException(f"No recording matches {' '.join(ids)}")
    failed = []
    for r in rows:
        if r['raw'] != 'ok' or not r['nas_path']:
            click.echo(f"{r['id']}: skipped (raw={r['raw']}, NAS path={r['nas_path'] or '-'})")
            continue
        click.secho(f"{r['id']}  ({r['size_gb']} GB)", bold=True)
        last = [0.0]

        def progress(rel, done, total):
            if time.time() - last[0] > 5:
                last[0] = time.time()
                click.echo(f"  {100.0 * done / max(total, 1):5.1f}%  {rel}", err=True)
        res = trk.verify(r['path'], r['nas_path'], progress)
        trk.record_verification(tracker, r['id'], res)
        if res['ok']:
            click.secho(f"  OK: {res['n_files']} files identical", fg='green')
        else:
            failed.append(r['id'])
            for rel, why in res['bad'][:20]:
                click.secho(f"  {why}: {rel}", fg='red')
    if failed:
        raise click.ClickException("Verification failed for: " + ', '.join(failed))


for _c in (datasets_init, datasets_scan, datasets_status, datasets_show, datasets_backup, datasets_verify):
    datasets.add_command(_c)

cli.add_command(datasets)
cli.add_command(info)
cli.add_command(rhd_header)
cli.add_command(wav_info)
cli.add_command(create_site)
cli.add_command(create_config)
cli.add_command(create_remote_config)
cli.add_command(list_sites)
cli.add_command(unittest)
cli.add_command(download_site)
cli.add_command(gensinglesitefiles)
cli.add_command(sortsinglesite)
cli.add_command(addsortedunits)
cli.add_command(gennwb)
cli.add_command(add_ripples)
cli.add_command(add_hq_audio)
cli.add_command(audio_only_nwb)
cli.add_command(add_soundsep_segments)
cli.add_command(gen_filelists)
cli.add_command(read_rhd_settings)
cli.add_command(runpipelinejob)
cli.add_command(update_filelist)
cli.add_command(npx_sort)
cli.add_command(npx_gen_nwb)
cli.add_command(npx_add_units)
cli.add_command(auto_curate_cmd)
# cli.add_command(rhd)

if __name__ == "__main__":
    cli()
