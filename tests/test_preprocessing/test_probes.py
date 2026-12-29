import os
import tempfile
import unittest

from songephys.preprocess.ephys.probes import (
    PROBE_FILES, REPO_PROBE_DIR, find_probe_file, get_probe_name, load_site_probe, site_channels,
    check_recorded_channels)


class TestProbeName(unittest.TestCase):
    def test_site_overrides_project(self):
        self.assertEqual(get_probe_name({'probe': 'H10'}, {'EPHYS': {'PROBE': 'H15'}}), 'H10')

    def test_project_when_site_has_none(self):
        self.assertEqual(get_probe_name({}, {'EPHYS': {'PROBE': 'H15'}}), 'H15')
        self.assertEqual(get_probe_name({'probe': None}, {'EPHYS': {'PROBE': 'H15'}}), 'H15')

    def test_older_key_and_default(self):
        self.assertEqual(get_probe_name({}, {'EPHYS': {'PROBETYPE': 'P1'}}), 'P1')
        self.assertEqual(get_probe_name({}, {'EPHYS': {'PROBE': 'H15', 'PROBETYPE': 'P1'}}), 'H15')
        self.assertEqual(get_probe_name({}, {'EPHYS': {}}, default='H15'), 'H15')


class TestFindProbeFile(unittest.TestCase):
    def test_every_known_probe_is_in_the_repo(self):
        for key, filename in PROBE_FILES.items():
            self.assertEqual(find_probe_file(key), os.path.join(REPO_PROBE_DIR, filename))

    def test_kilosort_folder_wins_over_repo(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, PROBE_FILES['H15'])
            open(p, 'w').close()
            self.assertEqual(find_probe_file('H15', [d]), p)
            self.assertEqual(find_probe_file('h15', [d]), p)       # case doesn't matter

    def test_file_name_and_path(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'new_probe.json')
            open(p, 'w').close()
            self.assertEqual(find_probe_file('new_probe.json', [d]), p)
            self.assertEqual(find_probe_file(p), p)

    def test_unknown_probe_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'H99'):
            find_probe_file('H99')


class TestLoad(unittest.TestCase):
    def test_known_probes_load_with_kilosort(self):
        for key in ('P1', 'H10', 'H15'):    # microprobes_16ch.prb isn't in Kilosort's .prb format
            prb, name, _ = load_site_probe({'probe': key}, {'EPHYS': {'PROBE': 'H15'}})
            self.assertEqual(name, key)
            self.assertEqual(len(prb['chanMap']), prb['n_chan'])

class TestSiteChannels(unittest.TestCase):
    """Probe restricted to the channels in the site's binary (recorded_channels / bad_channels)."""

    def setUp(self):
        import numpy as np
        # 6 sites; site i is Intan channel chanMap[i]
        self.prb = dict(chanMap=np.array([3, 0, 5, 1, 4, 2]), xc=np.arange(6) * 10.0,
                        yc=np.arange(6) * 100.0, kcoords=np.array([0, 0, 0, 1, 1, 1]), n_chan=6)

    def test_no_subset_keeps_the_probe(self):
        prb, intan = site_channels(self.prb, {})
        self.assertEqual(list(prb['chanMap']), [3, 0, 5, 1, 4, 2])
        self.assertEqual(list(intan), [3, 0, 5, 1, 4, 2])
        self.assertEqual(prb['n_chan'], 6)
        self.assertEqual(list(self.prb['chanMap']), [3, 0, 5, 1, 4, 2])   # input not modified

    def test_recorded_channels(self):
        # binary columns are Intan channels 1, 4, 5 in that order
        prb, intan = site_channels(self.prb, {'recorded_channels': [5, 1, 4]})
        self.assertEqual(list(intan), [5, 1, 4])           # probe order
        self.assertEqual(list(prb['chanMap']), [2, 0, 1])  # their columns
        self.assertEqual(list(prb['xc']), [20.0, 30.0, 40.0])
        self.assertEqual(list(prb['kcoords']), [0, 1, 1])
        self.assertEqual(prb['n_chan'], 3)

    def test_bad_channels_as_before(self):
        prb, intan = site_channels(self.prb, {'bad_channels': [0, 4]})
        self.assertEqual(list(intan), [3, 5, 1, 2])
        self.assertEqual(list(prb['chanMap']), [2, 3, 0, 1])

    def test_recorded_and_bad(self):
        prb, intan = site_channels(self.prb, {'recorded_channels': [1, 3, 4, 5], 'bad_channels': [4]})
        self.assertEqual(list(intan), [3, 5, 1])
        self.assertEqual(list(prb['chanMap']), [1, 2, 0])

    def test_recorded_channel_not_on_probe(self):
        with self.assertRaises(ValueError):
            site_channels(self.prb, {'recorded_channels': [1, 9]})

    def test_config_must_match_the_recording(self):
        check_recorded_channels({}, ['A-000', 'A-001'])                                   # nothing listed
        check_recorded_channels({'recorded_channels': [5, 1]}, ['A-001', 'A-005'])
        with self.assertRaisesRegex(ValueError, r'not recorded: \[5\]. Recorded but not listed: \[2\]'):
            check_recorded_channels({'recorded_channels': [1, 5]}, ['A-001', 'A-002'])


class TestSettingsFile(unittest.TestCase):
    def test_channels_switched_off_in_intan(self):
        from songephys.cli import parse_settings_file
        chan = '<Channel NativeChannelName="%s" CustomChannelName="%s" Enabled="%s"/>'
        xml = '<IntanRHX><SignalGroup Prefix="A">%s</SignalGroup></IntanRHX>' % ''.join(chan % c for c in [
            ('A-000', 'A-000', 'True'), ('A-001', 'A-001', 'False'), ('A-002', 'renamed', 'True'),
            ('A-AUX1', 'A-AUX1', 'True'), ('A-VDD1', 'A-VDD1', 'False')])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'settings.xml')
            with open(p, 'w') as f:
                f.write(xml)
            cfg = parse_settings_file(p)
        self.assertEqual(cfg['AmplifierNative'], ['A-000', 'A-002'])
        self.assertEqual(cfg['AmplifierOff'], ['A-001'])


if __name__ == '__main__':
    unittest.main()
