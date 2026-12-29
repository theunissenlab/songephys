import os
import tempfile
import unittest

from songephys.analysis import call_session as S

SITE = '''bird: Blue1
raw_dir: {d}
processed_dir: {d}
nwb_dir: {d}
ni: {{analog: {{0: mic_b, 1: mic_a, 2: speaker_copy}}}}
sessions: {{ {s} }}
'''


class TestCallSession(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        self.site = self.make('LMAN', 'Blue1', 'rec1')

    def make(self, area, bird, name, sessions=None):
        d = os.path.join(self.root, area, bird, 'sites', name + '_g0')
        os.makedirs(d)
        with open(os.path.join(d, 'site_config.yaml'), 'w') as f:
            f.write(SITE.format(d=d, s=sessions or name + ': {}'))
        return os.path.join(d, 'site_config.yaml')

    def write(self, text):
        with open(S.paths(self.site)['SETTINGS'], 'w') as f:
            f.write(text)

    def test_find(self):
        for n in ('rec1', 'rec1_g0'):
            self.assertEqual(S.find_site(n, self.root), self.site)
        self.assertEqual(S.find_site(os.path.dirname(self.site)), self.site)
        with self.assertRaises(FileNotFoundError):
            S.find_site('rec', self.root)
        self.make('RA', 'Red2', 'rec1')
        with self.assertRaises(FileNotFoundError):     # two birds with that session name
            S.find_site('rec1', self.root)

    def test_paths(self):
        p = S.paths(self.site)
        self.assertEqual(p['OUT_ROOT'], os.path.join(self.root, 'LMAN', 'Blue1', 'call_analysis'))
        self.assertEqual(p['NWB'], os.path.join(os.path.dirname(self.site), 'rec1.nwb'))
        two = self.make('RA', 'Red2', 'x', 'a: {}, b: {}')
        with self.assertRaises(ValueError):
            S.paths(two)
        self.assertEqual(S.paths(two, 'b')['SESSION'], 'b')

    def test_out_root(self):
        project = os.path.join(self.root, 'LMAN', 'Blue1')
        for line, want in (('', os.path.join(project, 'call_analysis')), ('OUT_ROOT: null', os.path.join(project, 'call_analysis')),
                           ('OUT_ROOT: analysis/call_analysis', os.path.join(project, 'analysis', 'call_analysis')),
                           ("OUT_ROOT: '%s'" % self.root, self.root)):
            self.write('MIC: m\n%s\n' % line)
            self.assertEqual(S.paths(self.site)['OUT_ROOT'], want)
            self.assertEqual(S.load(self.site)['OUT_ROOT'], want)

    def test_template(self):
        with self.assertRaises(FileNotFoundError):
            S.load(self.site)
        S.write_template(self.site)
        s = S.load(self.site)
        self.assertEqual((s['MIC'], s['OTHER_MICS'], s['CALLERS']), ('mic_a', ['mic_b'], None))
        self.assertEqual({k: s[k] for k in S.DEFAULTS if k not in ('MIC', 'OTHER_MICS', 'OUT_ROOT')},
                         {k: v for k, v in S.DEFAULTS.items() if k not in ('MIC', 'OTHER_MICS', 'OUT_ROOT')})
        with self.assertRaises(FileExistsError):
            S.write_template(self.site)

    def test_checks(self):
        self.write('MIC: m\nMERGES: null\nCALLERS:\n  A: {bird: x, channel: 0, mic: m}\n  F: {bird: y, channel: 1, mic: n}\n')
        s = S.load(self.site)
        self.assertEqual((s['OWN'], s['MERGES']), ('A', []))
        self.assertEqual([S.caller_name(s, k) for k in 'AF'], ['A', 'female'])
        for bad in ('MIC: m\nMERGE: []\n', 'OTHER_MICS: [m]\n', 'MIC: m\nCALLERS: {A: {bird: x}}\n',
                    'MIC: m\nOWN: Z\nCALLERS: {A: {bird: x, channel: 0, mic: m}}\n'):
            self.write(bad)
            with self.assertRaises(ValueError):
                S.load(self.site)


if __name__ == '__main__':
    unittest.main()
