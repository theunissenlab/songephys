"""songephys.pipeline.hq_audio: clock fit, placement, overlap handling and segments, on synthetic data"""
import os
import shutil
import tempfile
import unittest
from datetime import datetime

import numpy as np
import pandas as pd
import soundfile as sf

from songephys.pipeline import hq_audio


class TestHQAudio(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_fit_clock_recovers_drift_and_offset(self):
        fp_rate, fs = 100000.0, 30000.0
        a_true, b_true = fs / fp_rate * (1 + 6e-6), -37556685.0
        fp = np.sort(np.random.default_rng(0).integers(2e8, 2e9, 200))
        edges = np.round(a_true * fp + b_true).astype(np.int64)
        edges = np.sort(np.concatenate([edges, edges[:5] + 3000]))  # some unrelated edges too
        guess = b_true / fs + 0.7  # the wall clock is ~0.7 s off
        a, b, matched, resid = hq_audio.fit_clock(fp, fp_rate, guess, edges, fs)
        self.assertAlmostEqual(a / a_true, 1.0, places=8)
        self.assertLess(np.abs(resid).max(), 0.05)
        self.assertTrue(matched.all())

    def test_write_places_audio_dedupes_overlap(self):
        from dateutil.tz import tzlocal
        from pynwb import NWBFile, NWBHDF5IO
        rate = 1000.0
        rng = np.random.default_rng(1)
        a = rng.standard_normal(3000).astype(np.float32)          # file A: grid 5000..8000
        b = np.concatenate([a[2000:], rng.standard_normal(2000)]).astype(np.float32)  # B repeats A's last 1000
        for name, x in (("A.wav", a), ("B.wav", b)):
            sf.write(os.path.join(self.dir, name), x, int(rate), subtype="FLOAT")
        files = pd.DataFrame(dict(session="s", file=["A.wav", "B.wav"],
                                  path=[os.path.join(self.dir, f) for f in ("A.wav", "B.wav")],
                                  frames=[3000, 3000], fp_start_sample=[0, 2000], start_time=[5.0, 7.0],
                                  stop_time=[8.0, 10.0], song_ttl_time=[7.0, 9.0], residual_ms=[0.1, -0.1],
                                  in_recording=True))
        segs = pd.DataFrame(dict(segment_id=[1, 2, 3], file=["A.wav", "B.wav", "B.wav"],
                                 start_frame=[2500, 500, 1500], stop_frame=[2600, 600, 1600],
                                 tags=[[], ["x"], []], source="Mic", channel=0))
        nwb_path = os.path.join(self.dir, "t.nwb")
        with NWBHDF5IO(nwb_path, "w") as io:
            io.write(NWBFile(session_description="t", identifier="t",
                             session_start_time=datetime(2026, 1, 1, tzinfo=tzlocal())))
        nf, ns, viewed = hq_audio.write_hq_audio_nwb(nwb_path, files, rate, 20000, segments=segs, progress=False,
                                                     soundsep_channel=1)
        self.assertEqual((nf, ns), (2, 2))  # B's segment 2 is A's segment 1 again
        self.assertTrue(viewed)
        import h5py
        with h5py.File(nwb_path, "r") as h:  # soundsep's format: seconds, source, JSON tags
            g = h["intervals/soundsep_segments"]
            np.testing.assert_allclose(g["start_time"][:], [7.5, 8.5])
            self.assertEqual(list(g["source_channel"][:]), [1, 1])
            self.assertEqual(g["tags"][0], b'["x"]')
        self.assertFalse(hq_audio.write_soundsep_view(nwb_path, []))  # never replaces soundsep's own table
        with NWBHDF5IO(nwb_path, "r") as io:
            nwb = io.read()
            d = nwb.acquisition["audio_hq"].data
            np.testing.assert_array_equal(d[5000:8000], a)
            np.testing.assert_array_equal(d[8000:10000], b[1000:])
            self.assertFalse(np.any(d[:5000]) or np.any(d[10000:]))
            st = nwb.intervals["audio_hq_segments"].to_dataframe()
            self.assertEqual(list(st.segment_id), [1, 3])
            self.assertEqual(list(st.tags.iloc[0]), ["x"])  # the dropped copy's tag is kept
            ref = st.timeseries.iloc[1][0]
            self.assertEqual((ref.idx_start, ref.count), (8500, 100))

    def test_read_soundsep_segments_maps_to_files(self):
        d = os.path.join(self.dir, "ss")
        os.makedirs(os.path.join(d, "_appdata", "save"))
        pd.DataFrame(dict(Block=[0, 1], AudioFile=["00001_A.wav", "00002_B.wav"], OriginalPath=["x/A.wav", "x/B.wav"],
                          Frames=[3000, 2000], SampleRate=1000, StartIndex=[0, 3000], Linked=1)).to_csv(
            os.path.join(d, "feedbackplease_files.csv"), index=False)
        pd.DataFrame(dict(SourceName="Mic", SourceChannel=0, StartIndex=[100, 3100, 2900], StopIndex=[200, 3300, 3100],
                          Tags=['["A"]', "[]", "[]"], Coords="null", SegmentID=[0, 1, 2])).to_csv(
            os.path.join(d, "_appdata", "save", "segments.csv"), index=False)
        s = hq_audio.read_soundsep_segments(d)
        self.assertEqual(list(s.file), ["A.wav", "B.wav", "A.wav"])
        self.assertEqual(list(s.start_frame), [100, 100, 2900])
        self.assertEqual(list(s.stop_frame), [200, 300, 3000])  # clipped at the end of A
        self.assertEqual(s.tags.iloc[0], ["A"])

    def test_audio_only_nwb_with_soundsep_project(self):
        import h5py
        rate = 1000.0
        rec = os.path.join(self.dir, "rec")
        audio = os.path.join(rec, "Audio")
        os.makedirs(audio)
        rng = np.random.default_rng(2)
        a, b = rng.standard_normal(3000).astype(np.float32), rng.standard_normal(2000).astype(np.float32)
        sf.write(os.path.join(audio, "S_A.wav"), a, int(rate), subtype="FLOAT")
        sf.write(os.path.join(audio, "S_B.wav"), b, int(rate), subtype="FLOAT")
        base = os.path.join(audio, "S_20260101_120000_session")
        pd.DataFrame(dict(file=["20260101/S_A.wav", "20260101/S_B.wav", "20260102/S_C.wav"],
                          start_time=["2026-01-01 12:00:05.000", "2026-01-01 12:00:20.000", "2026-01-02 09:00:00.000"],
                          start_sample=[5000, 20000, 75600000], end_sample=[8000, 22000, 75601000],
                          start_s=[5.0, 20.0, 75600.0], duration_s=[1.0, 0.0, 1.0], pre_roll_s=2,
                          channels=1)).to_csv(base + "_songs.csv", index=False)
        open(base + "_settings.ini", "w").write("hw.sample_rate = 1000\nfb.ttl_pulse_ms = 5\n")
        pd.DataFrame(dict(sample=[7000, 7500, 7600, 21000, 21500], time_ms=0,
                          event=["song on", "match", "match", "song on", "song off"],
                          value=0.1, detail=["", "target A", "target A  (blocked: no song)", "", ""])).to_csv(
            base + "_events.csv", index=False)
        ss = os.path.join(rec, "soundsep")
        os.makedirs(os.path.join(ss, "_appdata", "save"))
        pd.DataFrame(dict(Block=[0, 1], AudioFile=["00000_S_A.wav", "00001_S_B.wav"],
                          OriginalPath=["d/S_A.wav", "d/S_B.wav"],
                          Frames=[3000, 2000], SampleRate=1000, StartIndex=[0, 3000], Linked=1)).to_csv(
            os.path.join(ss, "feedbackplease_files.csv"), index=False)
        pd.DataFrame(dict(SourceName="Mic", SourceChannel=0, StartIndex=[100, 3500], StopIndex=[200, 3600],
                          Tags="[]", Coords="null", SegmentID=[0, 1])).to_csv(
            os.path.join(ss, "_appdata", "save", "segments.csv"), index=False)

        nwb_path = os.path.join(self.dir, "site", "site.nwb")
        files, ttl, _, _, n_seg = hq_audio.make_audio_only_nwb(audio, nwb_path, "t", "bird", progress=False)
        self.assertEqual(n_seg, 2)  # found <recording>/soundsep by itself
        self.assertEqual(int(files.in_recording.sum()), 2)  # S_C is not on disk
        self.assertEqual(sorted(ttl.name), ["Match", "Song", "Song"])  # the blocked match is not a TTL
        with h5py.File(nwb_path, "r") as h:
            np.testing.assert_array_equal(h["acquisition/audio_hq/data"][5000:8000], a)
            self.assertEqual(h["acquisition/audio_hq/data"].shape[0], 22000)  # ends with the last WAV on disk
            np.testing.assert_allclose(h["intervals/soundsep_segments/start_time"][:], [5.1, 20.5])
            self.assertEqual(list(h["intervals/soundsep_segments/source_channel"][:]), [0, 0])
            np.testing.assert_allclose(h["acquisition/ttl_events/timestamp"][:], [7.0, 7.5, 21.0])
        with self.assertRaises(ValueError):
            hq_audio.make_audio_only_nwb(audio, os.path.join(self.dir, "x.nwb"), "t", soundsep_dir=audio)


if __name__ == "__main__":
    unittest.main()
