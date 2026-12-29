import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from songephys.postprocess import stim_spike_check as ssc


def waveform(nt=61, n_chan=12, peak_chan=5, amp=12.0, width=4.0, n0=20):
    t = np.arange(nt) - n0
    w = -amp * np.exp(-0.5 * (t / width) ** 2) + 0.4 * amp * np.exp(-0.5 * ((t - 12) / 7.0) ** 2)
    space = np.exp(-0.5 * ((np.arange(n_chan) - peak_chan) / 1.5) ** 2)
    return w[:, None] * space[None, :]


class TestMaskedScores(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.own = waveform()
        self.other = waveform(peak_chan=8, width=6.0)
        self.noise = lambda n: self.rng.normal(0, 1, (n,) + self.own.shape)

    def test_real_spike_fits_own_template(self):
        s = ssc.masked_scores(self.own + self.noise(200), self.own, self.other[None])
        np.testing.assert_allclose(s['amp'].mean(), 1.0, atol=0.05)
        np.testing.assert_allclose(s['resid'].mean(), 1.0, atol=0.1)
        self.assertTrue((s['margin'] > 0).all())
        self.assertEqual(s['frac_valid'], 1.0)

    def test_blanked_samples_are_ignored(self):
        X = self.own + self.noise(200)
        valid = np.ones(61, bool)
        valid[:18] = False
        X[:, ~valid] = 0                                  # the pipeline zeroes the blank
        s = ssc.masked_scores(X, self.own, self.other[None], valid)
        np.testing.assert_allclose(s['amp'].mean(), 1.0, atol=0.05)
        np.testing.assert_allclose(s['resid'].mean(), 1.0, atol=0.1)
        self.assertLess(s['frac_valid'], 1.0)
        self.assertGreater(s['frac_valid'], 0.5)

    def test_other_units_spike_has_negative_margin(self):
        s = ssc.masked_scores(self.other + self.noise(200), self.own, self.other[None])
        self.assertTrue((s['margin'] < 0).all())
        self.assertTrue((s['best_other'] == 0).all())

    def test_shift_is_tolerated(self):
        X = np.roll(self.own, 2, axis=0) + self.noise(50)
        s0 = ssc.masked_scores(X, self.own, max_shift=0)
        s2 = ssc.masked_scores(X, self.own, max_shift=2)
        self.assertGreater(s2['ev_own'].mean(), s0['ev_own'].mean())

    def test_percentile_and_classify(self):
        base = np.arange(100.0)
        np.testing.assert_allclose(ssc.percentile_vs(base, [99.5, -1], 'high'), [0, 1])
        np.testing.assert_allclose(ssc.percentile_vs(base, [99.5, -1], 'low'), [1, 0])
        self.assertLess(ssc.percentile_vs(base, 200, 'two'), 0.01)
        v = ssc.classify(frac_valid=np.array([0.9, 0.1, 0.9, 0.9, 0.9, 0.9]),
                         p_resid=np.array([0.5, 0.5, 0.001, 0.001, 0.5, 0.001]),
                         p_amp=np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
                         margin=np.array([0.2, 0.2, 0.2, 0.2, -0.1, -0.3]),
                         p_margin=np.array([0.5, 0.5, 0.5, 0.5, 0.01, 0.0]),
                         far_rms=np.array([1.0, 1.0, 1.0, 5.0, 1.0, 1.0]), far_hi=2.0,
                         resid_other=np.array([9.0, 9.0, 9.0, 9.0, 9.0, 1.0]), resid_hi=1.3)
        self.assertEqual(list(v), ['ok', 'unscorable', 'bad_fit', 'artifact', 'ambiguous', 'other_unit'])

    def test_bigger_unit_with_same_shape_is_other_unit(self):
        big = 2.0 * self.own
        X = big + self.noise(300)
        s = ssc.masked_scores(X, self.own, big[None])
        b = ssc.masked_scores(self.own + self.noise(300), self.own, big[None])
        v = ssc.classify(1.0, ssc.percentile_vs(b['resid'], s['resid'], 'high'),
                         ssc.percentile_vs(b['amp'], s['amp'], 'two'), s['margin'],
                         ssc.percentile_vs(b['margin'], s['margin'], 'low'), 1.0, 2.0,
                         s['resid_other'], np.percentile(b['resid'], 99))
        self.assertGreater((v == 'other_unit').mean(), 0.95)


class TestOnSyntheticSort(unittest.TestCase):
    """A tiny fake Kilosort folder: one unit, 40 pulses with a blank, antidromic spikes at 3 ms on half
    of them, plus artefact lumps right after the blank that the 'sorter' also called spikes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        rng = np.random.default_rng(1)
        fs, n_chan, nt, n0, n = 30000, 16, 61, 20, 30000 * 60
        gain = 5.0                                               # counts per noise SD
        x = rng.normal(0, gain, (n, n_chan))
        w = waveform(nt, n_chan, peak_chan=6) * gain
        base_t = np.sort(rng.choice(np.arange(1000, n - 1000, 150), 1500, replace=False))
        onsets = np.arange(40) * fs + fs // 2
        base_t = base_t[np.abs(base_t[:, None] - onsets[None]).min(1) > 3000]
        real_t = onsets[::2] + 90                                # 3.0 ms
        fake_t = onsets[1::2] + 66                               # 2.2 ms, artefact only
        for t in np.r_[base_t, real_t]:
            x[t - n0:t - n0 + nt] += w
        lump = 60.0 * np.exp(-np.arange(40) / 8.0)[:, None] * np.ones((1, n_chan))   # same on every channel
        for on in onsets[1::2]:
            x[on + 60:on + 100] += lump
        for on in onsets:
            x[on - 15:on + 60] = 0
        x.astype(np.int16).tofile(os.path.join(d, 'data.bin'))
        st = np.sort(np.r_[base_t, real_t, fake_t])
        np.save(os.path.join(d, 'spike_times.npy'), st)
        np.save(os.path.join(d, 'spike_templates.npy'), np.zeros(len(st), np.int32))
        np.save(os.path.join(d, 'spike_clusters.npy'), np.zeros(len(st), np.int32))
        np.save(os.path.join(d, 'templates.npy'), (w / gain)[None].astype(np.float32))
        np.save(os.path.join(d, 'whitening_mat.npy'), np.eye(n_chan, dtype=np.float32) / gain)
        np.save(os.path.join(d, 'channel_positions.npy'), np.c_[np.zeros(n_chan), np.arange(n_chan) * 50.0])
        np.save(os.path.join(d, 'ops.npy'), dict(nt0min=n0, Th_learned=8.0), allow_pickle=True)
        with open(os.path.join(d, 'params.py'), 'w') as f:
            f.write("n_channels_dat = %d\nsample_rate = %d\ndtype = 'int16'\ndat_path = ['data.bin']\n" % (n_chan, fs))
        pd.DataFrame(dict(time_s=onsets / fs, sample=onsets, event='stim', delivered=True, bout=0,
                          polarity='-', current_ua=500.0)).to_csv(os.path.join(d, 'events.csv'), index=False)
        self.d, self.real_t, self.fake_t, self.onsets = d, real_t, fake_t, onsets

    def tearDown(self):
        self.tmp.cleanup()

    def test_blank_found_and_spikes_classified(self):
        out = ssc.run_stim_spike_check(self.d, curve_min_spikes=5, progress=False, far_um=150.0)
        sort = out['sort']
        np.testing.assert_array_equal(sort.blank[:, 0] - self.onsets, -15)
        np.testing.assert_array_equal(sort.blank[:, 1] - self.onsets, 60)
        sp = out['spikes']
        real = sp[sp['sample'].isin(self.real_t)]
        fake = sp[sp['sample'].isin(self.fake_t)]
        self.assertEqual(len(real), len(self.real_t))
        self.assertGreater((real.verdict == 'ok').mean(), 0.9)
        self.assertEqual((fake.verdict == 'ok').sum(), 0)
        np.testing.assert_allclose(real.latency_ms, 3.0)
        for f in ('stim_spike_check.csv', 'stim_unit_check.csv', 'stim_detect_curve.csv', 'cluster_stim_ok.tsv'):
            self.assertTrue(os.path.exists(os.path.join(self.d, f)))

    def test_detection_curve_rises_after_the_blank(self):
        out = ssc.run_stim_spike_check(self.d, curve_min_spikes=5, progress=False, far_um=150.0, write=False)
        c = out['curve'].set_index('latency_ms')
        self.assertGreater(c.detect_base.iloc[0], 0.95)
        self.assertLess(c.detect[1.0], 0.05)              # peak inside the blank
        self.assertGreater(c.detect[4.0], 0.9)
        e = out['units'].earliest_detect_ms.iloc[0]
        self.assertTrue(1.5 < e < 3.5, e)

class TestReassign(unittest.TestCase):
    """Two units with the same shape (unit 1 twice the size of unit 0). After pulses: unit 1 spikes
    that the sorter labelled as unit 0, unit 0 spikes labelled correctly, one spike detected twice,
    and artefact-only detections."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        rng = np.random.default_rng(2)
        fs, n_chan, nt, n0, n = 30000, 16, 61, 20, 30000 * 60
        gain = 5.0
        x = rng.normal(0, gain, (n, n_chan))
        w0 = waveform(nt, n_chan, peak_chan=6) * gain
        w1 = 2.0 * w0
        onsets = np.arange(40) * fs + fs // 2
        far = lambda t: t[np.abs(t[:, None] - onsets[None]).min(1) > 3000]
        grid = np.arange(1000, n - 1000, 300)
        pick = rng.choice(len(grid), 1600, replace=False)
        b0, b1 = far(np.sort(grid[pick[:800]])), far(np.sort(grid[pick[800:]]))
        right_t = onsets[0::4] + 90                              # unit 0, labelled 0
        wrong_t = onsets[1::4] + 150                             # unit 1, labelled 0
        fake_t = onsets[2::4] + 66                               # artefact only, labelled 0
        dup_t = onsets[3::4] + 120                               # unit 0, detected twice (labels 0 and 1)
        for t in np.r_[b0, right_t, dup_t]:
            x[t - n0:t - n0 + nt] += w0
        for t in np.r_[b1, wrong_t]:
            x[t - n0:t - n0 + nt] += w1
        lump = 60.0 * np.exp(-np.arange(40) / 8.0)[:, None] * np.ones((1, n_chan))
        for on in onsets[2::4]:
            x[on + 60:on + 100] += lump
        for on in onsets:
            x[on - 15:on + 60] = 0
        x.astype(np.int16).tofile(os.path.join(d, 'data.bin'))
        st = np.r_[b0, right_t, wrong_t, fake_t, dup_t, b1, dup_t + 2]
        clu = np.r_[np.zeros(len(st) - len(b1) - len(dup_t)), np.ones(len(b1) + len(dup_t))].astype(np.int32)
        o = np.argsort(st, kind='stable')
        st, clu = st[o], clu[o]
        np.save(os.path.join(d, 'spike_times.npy'), st)
        np.save(os.path.join(d, 'spike_templates.npy'), clu)
        np.save(os.path.join(d, 'spike_clusters.npy'), clu)
        np.save(os.path.join(d, 'templates.npy'), np.stack([w0, w1]).astype(np.float32) / gain)
        np.save(os.path.join(d, 'whitening_mat.npy'), np.eye(n_chan, dtype=np.float32) / gain)
        np.save(os.path.join(d, 'channel_positions.npy'), np.c_[np.zeros(n_chan), np.arange(n_chan) * 50.0])
        np.save(os.path.join(d, 'ops.npy'), dict(nt0min=n0, Th_learned=8.0), allow_pickle=True)
        with open(os.path.join(d, 'params.py'), 'w') as f:
            f.write("n_channels_dat = %d\nsample_rate = %d\ndtype = 'int16'\ndat_path = ['data.bin']\n" % (n_chan, fs))
        pd.DataFrame(dict(time_s=onsets / fs, sample=onsets, event='stim', delivered=True, bout=0,
                          polarity='-', current_ua=500.0)).to_csv(os.path.join(d, 'events.csv'), index=False)
        self.d, self.t = d, dict(right=right_t, wrong=wrong_t, fake=fake_t, dup=dup_t)
        self.clu = clu

    def tearDown(self):
        self.tmp.cleanup()

    def test_fit_template_respects_amplitude_limits(self):
        rng = np.random.default_rng(0)
        w = waveform()
        X = 2.0 * w + rng.normal(0, 1, (50,) + w.shape)
        a, res, _, _ = ssc.fit_template(X, w)
        np.testing.assert_allclose(a, 1.4)
        self.assertGreater(res.mean(), 1.5)                       # a 2x spike is not this unit
        a, res, _, _ = ssc.fit_template(w + rng.normal(0, 1, (50,) + w.shape), w)
        np.testing.assert_allclose(res.mean(), 1.0, atol=0.1)

    def test_spikes_go_to_the_cluster_they_fit(self):
        out = ssc.run_stim_reassign(self.d, progress=False)
        df = out['spikes'].set_index('sample')
        n = len(self.t['right'])
        self.assertGreater((df.new_cluster[self.t['right']] == 0).mean(), 0.9)
        self.assertGreater((df.new_cluster[self.t['wrong']] == 1).mean(), 0.9)
        self.assertEqual((df.reason[self.t['wrong']] == 'moved').sum(), (df.new_cluster[self.t['wrong']] == 1).sum())
        self.assertTrue((df.new_cluster[self.t['fake']] == -1).all())
        # the double detection: both copies fit unit 0, only one survives
        both = out['spikes'][out['spikes']['sample'].isin(np.r_[self.t['dup'], self.t['dup'] + 2])]
        self.assertEqual(len(both), 2 * n)
        self.assertEqual((both.new_cluster == 0).sum(), n)
        self.assertEqual((both.reason == 'duplicate').sum(), n)
        # files: the sort itself is untouched, the fixed copy has the new labels
        np.testing.assert_array_equal(np.load(os.path.join(self.d, 'spike_clusters.npy')), self.clu)
        fixed = np.load(os.path.join(self.d, 'spike_clusters_stimfix.npy'))
        self.assertEqual(out['bad_id'], 2)
        self.assertEqual((fixed == 2).sum(), (out['spikes'].new_cluster == -1).sum())
        self.assertEqual((fixed != self.clu).sum(), (out['spikes'].reason != 'kept').sum())
        u = out['units'].set_index('cluster')
        self.assertGreaterEqual(u.gained[1], 9)



if __name__ == '__main__':
    unittest.main()
