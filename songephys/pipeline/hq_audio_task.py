"""Luigi task: add FeedbackPlease's high-rate song audio (and soundsep segments) to the site NWB

See songephys.pipeline.hq_audio for what is written and how the clocks are aligned.
"""
import json
import os

import numpy as np

from .pipeline_utils import LocalTask
from .file_setup import GenerateSingleSiteAudioFile, GenerateSingleSiteDigitalMemmap
from .nwb_utils import CreateSiteNWB, NWBIntervalsTarget, get_rhd_start_from_fn
from . import hq_audio
from ..preprocess.ephys.stim_artifact import find_ttl_edges, get_digital_channel_bits


class AddHQAudioNWB(LocalTask):
    """acquisition/audio_hq + intervals/audio_hq_files (+ intervals/audio_hq_segments)"""

    def requires(self):
        self.prerun_check()
        return {
            "site_nwb": CreateSiteNWB(site_dir=self.site_dir),
            "site_digital_memmap": GenerateSingleSiteDigitalMemmap(site_dir=self.site_dir),
            "site_audio": GenerateSingleSiteAudioFile(site_dir=self.site_dir),
        }

    def output(self):
        return NWBIntervalsTarget(self.input()["site_nwb"].path, "audio_hq_files")

    def run(self):
        site_config, project_config = self.site_config, self.project_config
        cfg = site_config.get("hq_audio") or {}
        rec_dir = hq_audio.default_recording_dir(site_config, project_config)
        audio_dir = cfg.get("audio_dir") or os.path.join(rec_dir, "Audio")
        soundsep_dir = cfg.get("soundsep_dir")
        if soundsep_dir is None and os.path.exists(os.path.join(rec_dir, "soundsep", "feedbackplease_files.csv")):
            soundsep_dir = os.path.join(rec_dir, "soundsep")

        sessions = hq_audio.read_feedbackplease_sessions(audio_dir)
        if not sessions:
            raise ValueError("No FeedbackPlease *_session_songs.csv with songs in %s" % audio_dir)
        rates = sorted({s["rate"] for s in sessions})
        if len(rates) != 1:
            raise ValueError("FeedbackPlease sessions at different rates: %s" % rates)
        rate = rates[0]

        # Intan Song line
        info = json.load(open(self.input()["site_digital_memmap"]["info"].path))
        fs, n = float(info["sampling_rate"]), int(info["num_samples"])
        if info["num_channels"] != 1:
            raise ValueError("Expected the packed digital word in the digital memmap")
        dig = np.memmap(self.input()["site_digital_memmap"]["bin"].path, dtype="uint16", mode="r")
        want = cfg.get("song_channel", "Song")
        bits = get_digital_channel_bits(site_config)
        bit = next((b for b, nm in bits if str(nm).strip().lower() == str(want).strip().lower() or b == want), None)
        if bit is None:
            raise ValueError("Digital channel %r not found in %s" % (want, bits))
        edges, _ = find_ttl_edges(lambda a, b: dig[a:b], n, bit=bit)
        print("Song line (bit %d): %d rising edges" % (bit, len(edges)))

        rhd = [f for f in site_config["filelist"] if f.endswith(".rhd")]
        intan_start = min(get_rhd_start_from_fn(f) for f in rhd)
        files, fits = hq_audio.align_sessions(sessions, edges, fs, intan_start, n)
        for f in fits:
            print("%s: %g Hz, drift %+.2f ppm, %d of %d 'song on' matched to Song edges, residual 5-95%% %.2f..%.2f ms"
                  % (f["session"], f["rate"], f["drift_ppm"], f["n_matched"], f["n_song_on"], f["resid_ms_p5"],
                     f["resid_ms_p95"]))
        missing = files.path.isna().sum()
        print("%d WAVs, %d inside the Intan recording, %d not found on disk" % (
            len(files), int(files.in_recording.sum()), int(missing)))

        # Check / correct the placement against the Intan recording of the same microphone
        mic_shift = None
        if cfg.get("mic_check", True):
            import soundfile as sf
            names = [str(x).strip().lower() for x in site_config.get("analog_channel_names", [])]
            ch = cfg.get("intan_mic_channel", names.index("microphone") if "microphone" in names else -1)
            audio_path = self.input()["site_audio"]["bin"].path
            n_ch = sf.info(audio_path).channels
            ch = ch % n_ch
            read_mic = lambda a, b: sf.read(audio_path, start=a, stop=b, dtype="float32", always_2d=True)[0][:, ch]
            lag, r = hq_audio.mic_lags(files, read_mic, fs, rate)
            files, mic_shift = hq_audio.apply_mic_correction(files, lag, r)
            ok = np.isfinite(lag) & (r > 0.3)
            if ok.any():
                print("Intan mic (channel %d) vs placed WAVs: %d of %d with a clear peak, lag median %+.3f ms "
                      "(5-95%% %+.3f..%+.3f); shifted by %+.3f ms" % (
                          ch, ok.sum(), len(lag), np.median(lag[ok]), *np.percentile(lag[ok], [5, 95]), mic_shift))
            else:
                print("Intan mic check: no clear cross-correlation peak; kept the TTL-based placement")
        files.to_csv(os.path.join(self.site_dir, "hq_audio_alignment.csv"), index=False)

        segments = None
        if soundsep_dir:
            segments = hq_audio.read_soundsep_segments(soundsep_dir)
            print("soundsep segments from %s: %d" % (soundsep_dir, len(segments)))
        n_grid = int(np.ceil(n / fs * rate))
        # Also as intervals/soundsep_segments on the Intan microphone, so soundsep's 'Open NWB file...'
        # shows them over acquisition/audio (skipped if the NWB already has soundsep segments).
        names = [str(x).strip().lower() for x in site_config.get("analog_channel_names", [])]
        view_ch = cfg.get("intan_mic_channel", names.index("microphone") if "microphone" in names else None)
        if not cfg.get("soundsep_view", True):
            view_ch = None
        n_files, n_seg, viewed = hq_audio.write_hq_audio_nwb(
            self.input()["site_nwb"].path, files, rate, n_grid, segments=segments, fits=fits,
            mic_shift_ms=mic_shift, soundsep_channel=view_ch)
        print("Wrote %d files and %d segments to %s" % (n_files, n_seg, self.input()["site_nwb"].path))
        if view_ch is not None and n_seg:
            print("soundsep view (intervals/soundsep_segments on audio channel %d): %s" % (
                view_ch, "written" if viewed else "skipped, the NWB already has soundsep segments"))
