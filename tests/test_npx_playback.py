import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from songephys.npx.playback import import_decoder, playback_stimuli, playback_trials, stimulus_files

# a checkout next to songephys, or EPHYS_PLAYBACK_DIR
CODE_DIR = os.environ.get('EPHYS_PLAYBACK_DIR', os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ephys_playback'))
try:
    decoder = import_decoder(CODE_DIR)
except ImportError:
    decoder = None

FS = 10000.0


def make_run(n, first_stim=1, test_sound=False):
    """(line, onsets in samples, log) of n trials of 0.5 s sounds."""
    parts, onsets, pos = [np.zeros(1000, bool)], [], 1000
    codes = [(first_stim + i, i + 1) for i in range(n)]
    if test_sound:
        codes.insert(1, (decoder.MAX_STIM_ID, decoder.MAX_TRIAL))
    for stim, trial in codes:
        line, on = decoder.trial_waveform(5000, FS, stim, trial)
        if trial != decoder.MAX_TRIAL:
            onsets.append(pos + on)
        parts += [line, np.zeros(1000, bool)]
        pos += len(line) + 1000
    log = pd.DataFrame(dict(trial=np.arange(1, n + 1), block=1, block_name='b', block_repeat=1,
                            stim_id=np.arange(n) + first_stim, stim_name=['d/s%d.wav' % i for i in range(n)],
                            duration_s=0.5, interval_s=1.0, block_wait_s=0.0, computer_time='', status='played'))
    return np.concatenate(parts), np.array(onsets), log


@unittest.skipIf(decoder is None, 'ephys_playback not found')
class TestPlaybackTrials(unittest.TestCase):
    def logs(self, *dfs):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        out = []
        for i, df in enumerate(dfs):
            out.append(os.path.join(d.name, 'run%d_trials.csv' % i))
            df.to_csv(out[-1], index=False)
        return out

    def test_two_runs_and_a_test_sound(self):
        a, on_a, log_a = make_run(4, test_sound=True)
        b, on_b, log_b = make_run(3, first_stim=7)
        t, s = playback_trials(np.r_[a, b], FS, self.logs(log_a, log_b), decoder)
        np.testing.assert_allclose(t.start_time, np.r_[on_a, on_b + len(a)] / FS)
        np.testing.assert_allclose(t.stop_time - t.start_time, 0.5)
        assert list(t.experiment_uid) == ['run0'] * 4 + ['run1'] * 3
        assert list(t.label[:2]) == ['s0', 's1'] and t.stimuli_name[0] == 's0.wav'
        assert list(s.n_matched) == [4, 3] and s.missing.sum() == []

    def test_mismatch_is_left_out_and_reported(self):
        a, _, log = make_run(4)
        log.loc[2, 'stim_id'] = 99
        t, s = playback_trials(a, FS, self.logs(log), decoder)
        assert list(t.trial_num) == [1, 2, 4] and s.missing[0] == [3]

    def test_errors(self):
        a, _, log = make_run(2)
        with self.assertRaises(ValueError):
            playback_trials(a, FS, self.logs(log, log), decoder)
        with self.assertRaises(ValueError):
            playback_trials(np.zeros(1000, bool), FS, self.logs(log), decoder)


class TestPlaybackStimuli(unittest.TestCase):
    def setUp(self):
        import soundfile as sf
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = d.name
        os.makedirs(os.path.join(self.d, 'x'))
        rng = np.random.default_rng(0)
        self.x = {n: rng.integers(-32768, 32767, k).astype('int16') for n, k in (('a.wav', 500), ('b.wav', 800))}
        for n, x in self.x.items():
            sf.write(os.path.join(self.d, 'x', n), x, 1000, subtype='PCM_16')
        names = ['b.wav', 'a.wav', 'b.wav']
        start = np.array([1.0, 3.0, 5.0])
        self.t = pd.DataFrame(dict(start_time=start, stop_time=start + [.8, .5, .8], stimuli_name=names,
                                   stimuli_path=['x/' + n for n in names]))
        self.log = os.path.join(self.d, 'run_trials.csv')
        pd.DataFrame(dict(stim_name=self.t.stimuli_path)).to_csv(self.log, index=False)
        self.files = stimulus_files([self.log], self.d)
        self.info = pd.DataFrame(dict(file=['b.wav', 'a.wav', 'c.wav'], bird=['B', 'A', 'C'], note=['n', None, 'm']))

    def test_exact_samples_and_info(self):
        c = playback_stimuli(self.t, self.files, self.info)
        self.assertEqual(c['stimuli_name'][0], ['a.wav', 'b.wav'])
        for n, w in zip(c['stimuli_name'][0], c['waveform'][0]):
            self.assertEqual(w.dtype, np.int16)
            np.testing.assert_array_equal(w, self.x[n])
        self.assertEqual((c['n_trials'][0], c['sample_rate'][0]), ([1, 2], [1000.0, 1000.0]))
        self.assertEqual((c['sample_format'][0], c['channels'][0]), (['PCM_16'] * 2, [1, 1]))
        self.assertEqual((c['bird'][0], c['note'][0]), (['A', 'B'], ['', 'n']))

    def test_list_written_by_the_playback_program(self):
        with self.assertRaises(ValueError):
            stimulus_files([self.log])
        pd.DataFrame(dict(stim_name=['x/a.wav', 'x/b.wav'], path=['p', 'q'])).to_csv(
            os.path.join(self.d, 'run_stimuli.csv'), index=False)
        self.assertEqual(stimulus_files([self.log]), {'x/a.wav': 'p', 'x/b.wav': 'q'})

    def test_wrong_files_stop(self):
        with self.assertRaises(ValueError):       # another length than was played
            playback_stimuli(self.t.assign(stop_time=self.t.stop_time + .01), self.files)
        with self.assertRaises(ValueError):       # a sound without info
            playback_stimuli(self.t, self.files, self.info[1:])
        os.remove(os.path.join(self.d, 'x', 'a.wav'))
        with self.assertRaises(FileNotFoundError):
            playback_stimuli(self.t, self.files)


if __name__ == '__main__':
    unittest.main()
