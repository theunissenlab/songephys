import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

from songephys.postprocess import auto_curate as ac

FS = 30000.0


def refractory_train(rate, T_s, dead_ms, rng):
    isi = rng.exponential(1 / rate, int(rate * T_s * 1.3)) + dead_ms / 1000
    t = np.cumsum(isi)
    return np.round(t[t < T_s] * FS).astype(np.int64)


def metric_row(**kw):
    """A clean good unit; override fields to trigger rules."""
    r = dict(cluster_id=0, n_spikes=20000, ref=0.03, exp_c=400.0, ptp_uv=120.0, negative=True, consistency=0.9,
             lobes=2, centre_frac=0.9, stim_2_4_n=0, footprint_ch=4, acg_peak_ms=25.0, acg_peak_ratio=1.0,
             halfwidth_ms=0.3, t2p_ms=0.5, isi_mode_ms=20.0, peak_y=500.0, KSLabel='good', stim_lat_p50=np.nan)
    r.update(kw)
    return r


class TestTrainMeasures(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_acg_ratio_refractory_vs_poisson(self):
        ref_t = refractory_train(10, 3600, 2.0, self.rng)
        poi_t = refractory_train(10, 3600, 0.0, self.rng)
        r_ref = ac.refractoriness(ac.acg_one_sided(ref_t, FS))[0]
        r_poi = ac.refractoriness(ac.acg_one_sided(poi_t, FS))[0]
        self.assertLess(r_ref, 0.05)
        self.assertGreater(r_poi, 0.8)
        self.assertLess(r_poi, 1.2)

    def test_duplicate_has_dup_near_one(self):
        t = refractory_train(10, 1800, 2.0, self.rng)
        d = np.sort(t + np.round(self.rng.normal(0, 0.2e-3 * FS, len(t))).astype(np.int64))
        dup, _ = ac.pair_check(t, d, FS)
        self.assertGreater(dup, 0.95)
        other = refractory_train(10, 1800, 2.0, self.rng)
        dup2, ref2 = ac.pair_check(t, other, FS)
        self.assertLess(dup2, 0.05)
        self.assertGreater(ref2, 0.7)

    def test_stim_locked_latency(self):
        stim = np.arange(1, 1800) * int(FS)
        pol = np.where(np.arange(len(stim)) % 2, '+', '-')
        bg = refractory_train(2, 1800, 2.0, self.rng)
        ev = stim + np.round((3.2 + self.rng.normal(0, 0.1, len(stim))) * FS / 1000).astype(np.int64)
        t = np.sort(np.r_[bg, ev])
        n, ratio = ac.stim_lock(t, stim, FS, int(1800 * FS), 2.0, 4.0)
        self.assertGreater(ratio, 50)
        lat, j, p = ac.stim_latencies(t, stim, pol, FS)
        self.assertAlmostEqual(np.median(lat), 3.2, delta=0.05)


class TestLabels(unittest.TestCase):
    def labels(self, *rows):
        m = pd.DataFrame([dict(metric_row(cluster_id=i), **r) for i, r in enumerate(rows)])
        return ac.label_units(m)

    def test_rules(self):
        L = self.labels({}, dict(ref=0.4), dict(ref=0.15), dict(ptp_uv=30),
                        dict(exp_c=4, n_spikes=150), dict(stim_2_4_n=3000), dict(lobes=5, KSLabel='good'),
                        dict(ptp_uv=55, halfwidth_ms=0.3, t2p_ms=0.8))
        self.assertEqual(list(L.label), ['good', 'mua', 'mua', 'mua', 'unsure', 'noise', 'noise', 'good'])
        self.assertTrue(L.review[7])                  # broad shallow wave: flagged, label kept
        self.assertTrue(L.review[4])                  # unsure goes to review
        self.assertIn('Kilosort called it good', L.review[6])
        self.assertFalse(L.review[1])

    def test_large_positive_rhythmic_unit_is_mua_for_review(self):
        L = self.labels(dict(negative=False, ref=0.3, ptp_uv=180, footprint_ch=4, acg_peak_ms=30, acg_peak_ratio=1.6),
                        dict(negative=False, ref=0.3, ptp_uv=180, footprint_ch=4, acg_peak_ms=30, acg_peak_ratio=1.0))
        self.assertEqual(list(L.label), ['mua', 'noise'])
        self.assertTrue(L.review[0])

    def test_stim_latency_note(self):
        evoked = dict(stim_2_4_n=3000, stim_lat_p10=3.1, stim_lat_p50=3.3, stim_lat_p90=3.6, stim_pulse_frac=0.9,
                      stim_plus_frac=0.5, stim_plus_pulses=0.5)
        artefact = dict(evoked, stim_lat_p10=1.8, stim_lat_p50=2.3, stim_lat_p90=2.9, stim_plus_frac=0.9)
        L = self.labels(evoked, artefact)
        self.assertTrue(any('evoked' in s for s in L.reasons[0]))
        self.assertTrue(any('artefact' in s for s in L.reasons[1]))


class TestPairDecisions(unittest.TestCase):
    def setUp(self):
        m = pd.DataFrame([metric_row(cluster_id=c, ptp_uv=a) for c, a in ((1, 150), (2, 150), (3, 150), (4, 300))])
        self.m = m
        self.L = ac.label_units(m)

    def pair(self, a, b, **kw):
        r = dict(a=a, b=b, wc=0.97, wcs=0.97, shift=0, dy=0.0, na=20000, nb=15000, tc=0.5, hi=3.0, exp=50.0,
                 score=1.0, dup=0.01, pair_ref=1.0, overlap=0.0, a_t05=0.0, a_t95=3600.0, b_t05=0.0, b_t95=3600.0)
        r.update(kw)
        return r

    def test_table(self):
        R = pd.DataFrame([
            self.pair(1, 2, score=0.1, pair_ref=0.05),                                       # same neuron
            self.pair(1, 3, dup=0.97),                                                        # duplicate
            self.pair(2, 3),                                                                  # different
            self.pair(1, 4, exp=2.0, tc=-0.8, a_t05=0, a_t95=3000, b_t05=3100, b_t95=9000),   # hand-off, amp change
            self.pair(2, 4, exp=0.0, tc=-0.5, overlap=0.9),                                   # untestable, not a hand-off
        ])
        act, notes, relabel = ac.decide_pairs(R, self.L, self.m)
        self.assertIn('merge? 2', act[1])               # 1 also hands off to 4: no longer certain
        self.assertIn('merge? 1', act[2])
        self.assertEqual(act[3], ['duplicate of 1'])
        self.assertEqual(relabel[3][0], 'noise')
        self.assertIn('merge? 4', act[1])
        self.assertTrue(any('stops as' in n for n in notes[4]))
        self.assertNotIn('merge? 4', act[2])
        R2 = pd.DataFrame([self.pair(1, 2, score=0.1, pair_ref=0.05)])
        self.assertEqual(ac.decide_pairs(R2, self.L, self.m)[0][1], ['merge 2'])


class TestEndToEnd(unittest.TestCase):
    """A tiny synthetic Kilosort folder with a binary, run through every stage."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        rng = np.random.default_rng(1)
        nch, T_s = 8, 60
        T = int(T_s * FS)
        pos = np.c_[np.zeros(nch), np.arange(nch) * 20.0]
        dat = rng.normal(0, 25, (T, nch)).astype(np.float32)
        tt = np.arange(-30, 60)
        shape = -np.exp(-(tt / 6.0) ** 2) + 0.35 * np.exp(-((tt - 15) / 12.0) ** 2)
        units = [(2, 600), (6, 400), (2, 600)]   # (peak channel, amplitude in counts); 2 duplicates 0
        times = [refractory_train(12, T_s - 1, 2.0, rng) for _ in range(2)]
        times.append(np.sort(times[0] + rng.integers(-3, 4, len(times[0]))))
        st, cl = [], []
        for c, ((pk, amp), t) in enumerate(zip(units, times)):
            t = t[(t > 200) & (t < T - 200)]
            if c < 2:
                gain = amp * np.exp(-np.abs(np.arange(nch) - pk) * 0.8)
                for s in t:
                    dat[s - 30:s + 60] += shape[:, None] * gain[None]
            st.append(t)
            cl.append(np.full(len(t), c))
        st, cl = np.concatenate(st), np.concatenate(cl)
        o = np.argsort(st, kind='stable')
        st, cl = st[o], cl[o]
        dat.astype(np.int16).tofile(os.path.join(self.d, 'site.bin'))
        np.save(os.path.join(self.d, 'spike_times.npy'), st.astype(np.uint64))
        np.save(os.path.join(self.d, 'spike_clusters.npy'), cl.astype(np.int32))
        np.save(os.path.join(self.d, 'spike_templates.npy'), cl.astype(np.int32))
        np.save(os.path.join(self.d, 'amplitudes.npy'), rng.uniform(10, 20, len(st)))
        np.save(os.path.join(self.d, 'channel_positions.npy'), pos)
        np.save(os.path.join(self.d, 'channel_map.npy'), np.arange(nch))
        np.save(os.path.join(self.d, 'similar_templates.npy'), np.array([[1, .2, .95], [.2, 1, .2], [.95, .2, 1]], np.float32))
        np.save(os.path.join(self.d, 'pc_features.npy'), rng.normal(size=(len(st), 3, 4)).astype(np.float32))
        pd.DataFrame({'cluster_id': [0, 1, 2], 'KSLabel': ['good', 'good', 'mua']}).to_csv(
            os.path.join(self.d, 'cluster_KSLabel.tsv'), sep='\t', index=False)
        with open(os.path.join(self.d, 'params.py'), 'w') as f:
            f.write("n_channels_dat = %d\nsample_rate = 30000\ndtype = 'int16'\ndat_path = ['site.bin']\n" % nch)
        stim = np.arange(5, 55) * int(FS)
        pd.DataFrame({'time_s': stim / FS, 'sample': stim, 'event': 'stim', 'polarity': '+'}).to_csv(
            os.path.join(self.d, 'events.csv'), index=False)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_run_writes_columns_and_refuses_to_overwrite(self):
        res = ac.auto_curate(self.d, sheets=False, progress=False)
        lab = res['labels']
        self.assertEqual(lab.at[0, 'label'], 'good')
        self.assertEqual(lab.at[1, 'label'], 'good')
        self.assertEqual(lab.at[2, 'label'], 'noise')
        self.assertEqual(lab.at[2, 'action'], 'duplicate of 0')
        for col in ('label', 'action', 'note'):
            f = os.path.join(self.d, 'cluster_claude_%s.tsv' % col)
            t = pd.read_csv(f, sep='\t')
            self.assertEqual(list(t.columns), ['cluster_id', 'claude_' + col])
            self.assertEqual(len(t), 3)
        self.assertTrue(os.path.exists(res['report']))
        with self.assertRaises(FileExistsError):
            ac.auto_curate(self.d, sheets=False, progress=False, reuse_metrics=True)
        ac.auto_curate(self.d, sheets=False, progress=False, reuse_metrics=True, overwrite=True)
        old = [d for d in os.listdir(os.path.join(self.d, 'claude_qc')) if d.startswith('old_')]
        self.assertEqual(len(old), 1)

    def test_curated_sort_is_refused(self):
        cl = np.load(os.path.join(self.d, 'spike_clusters.npy'))
        cl[cl == 2] = 0
        np.save(os.path.join(self.d, 'spike_clusters.npy'), cl)
        with self.assertRaises(ValueError):
            ac.auto_curate(self.d, sheets=False, progress=False)


def np2_layout(rows=12, shanks=(1, 2)):
    """Neuropixels 2.0 sites: two columns 32 um apart, 15 um rows, shanks 250 um apart."""
    pos, sh = [], []
    for s in shanks:
        for r in range(rows):
            for x in (27.0, 59.0):
                pos.append((x + 250 * (s - 1), 15.0 * r))
                sh.append(s)
    return np.array(pos), np.array(sh)


class TestProbeAndScale(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def meta(self, name, text):
        with open(os.path.join(self.d, name + '.meta'), 'w') as f:
            f.write(text)
        return os.path.join(self.d, name + '.bin')

    def test_scale(self):
        good = self.meta('run_g0_tcat.imec0.ap', 'imAiRangeMax=0.62\nimMaxInt=2048\nimChan0apGain=100\n')
        self.assertAlmostEqual(ac.uv_per_count(good), 3.0273, places=3)
        self.assertEqual(ac.uv_per_count(os.path.join(self.d, 'raw', 'site.bin')), 0.195)
        with self.assertRaises(ValueError):                       # SpikeGLX name, no meta
            ac.uv_per_count(os.path.join(self.d, 'other_g0_tcat.imec0.ap.bin'))
        with self.assertRaises(ValueError):                       # meta without the gain
            ac.uv_per_count(self.meta('x_g0_t0.imec0.ap', 'imAiRangeMax=0.62\nimMaxInt=2048\n'))

    def test_layout(self):
        y = np.r_[np.arange(10), 14, 20] * 20.0                    # linear, some sites missing
        self.assertEqual(ac.probe_layout(np.c_[0 * y, y], np.zeros(12)), (True, 20.0, 20.0))
        self.assertEqual(ac.probe_layout(*np2_layout()), (False, 15.0, 7.5))

    def test_neighbours_stay_on_the_shank(self):
        pos, sh = np2_layout()
        d = ac.channel_distance(pos, sh, 0)
        self.assertEqual(d[1], 32.0)
        self.assertEqual(d[2], 15.0)
        self.assertTrue(np.isinf(d[sh == 2]).all())
        lin = np.c_[np.zeros(5), np.arange(5) * 20.0]
        self.assertEqual(list(ac.channel_distance(lin, None, 1)), [20, 0, 20, 40, 60])

    def test_shift_moves_columns_onto_themselves(self):
        pos, sh = np2_layout(shanks=(1,))
        t = np.arange(90)
        wf = np.zeros((2, 90, len(pos)), np.float32)
        rng = np.random.default_rng(0)
        shapes = rng.normal(size=(6, 90))                          # a different shape on each site
        a = [i for i in range(len(pos)) if 60 <= pos[i, 1] <= 90]
        b = [i for i in range(len(pos)) if 90 <= pos[i, 1] <= 120]  # same sites two rows up
        wf[0][:, a], wf[1][:, b] = shapes.T, shapes.T
        g = ac._Grid(wf, pos, 15.0, by_column=True)
        r, s = g.best_shift(0, 1, 2)
        self.assertGreater(r, 0.999)
        self.assertEqual(s, -2)
        self.assertLess(g.best_shift(0, 1, 1)[0], 0.9)

    def test_footprint_limit_follows_site_density(self):
        row = metric_row(negative=False, ref=0.3, ptp_uv=180, footprint_ch=14, acg_peak_ms=30, acg_peak_ratio=1.6)
        m = pd.DataFrame([row])
        self.assertEqual(ac.label_units(m).label[0], 'noise')                                 # 280 um, linear
        self.assertEqual(ac.label_units(m, ac.Params(um_per_site=7.5)).label[0], 'mua')       # 105 um
        for n, lab in ((6, 'mua'), (7, 'noise')):                  # the old limit of 6 channels
            self.assertEqual(ac.label_units(m.assign(footprint_ch=n)).label[0], lab)


class TestShapeReview(unittest.TestCase):
    def test_flags_without_relabelling(self):
        m = pd.DataFrame([metric_row(cluster_id=0, negative=False, ref=0.33, ptp_uv=101, halfwidth_ms=0.13, footprint_ch=3),
                          metric_row(cluster_id=1, negative=False, ref=0.9, ptp_uv=60, halfwidth_ms=0.37, footprint_ch=15, KSLabel='mua'),
                          metric_row(cluster_id=2, ptp_uv=71, halfwidth_ms=0.30, centre_frac=0.64),
                          metric_row(cluster_id=3, ptp_uv=143, halfwidth_ms=0.37, centre_frac=0.74)])
        off, on = ac.label_units(m), ac.label_units(m, ac.Params(shape_review=True))
        self.assertEqual(list(off.label), ['noise', 'noise', 'good', 'good'])
        self.assertEqual(list(on.label), list(off.label))
        self.assertEqual([bool(v) for v in on.review], [True, False, True, False])
        self.assertIn('narrow (101 uV, halfwidth 0.13 ms, 3 ch)', on.reasons[0])
        self.assertIn('Kilosort called it good', off.review[0])         # unrelated flag, still there
        self.assertNotIn('narrow positive-going spike: mua or noise?', off.review[0])


class TestBurstRule(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.p = ac.Params(burst_rule=True)

    def bursty(self, rate=3, T_s=3600):
        """One neuron: bursts of 1-4 spikes 0.8-1.4 ms apart."""
        t0 = refractory_train(rate, T_s, 15.0, self.rng)
        k = self.rng.integers(0, 4, len(t0))
        gap = np.cumsum(self.rng.uniform(0.8, 1.4, (len(t0), 3)) * FS / 1000, axis=1)
        return np.sort(np.r_[t0, np.concatenate([(t0 + gap[:, i])[k > i] for i in range(3)])]).astype(np.int64)

    def test_burster_has_a_dip_and_a_mixture_has_none(self):
        one = self.bursty()
        self.assertGreater(ac.refractoriness(ac.acg_one_sided(one, FS))[0], 0.25)      # the old measure fails it
        dip, pk, exp = ac.burst_dip(one, FS, self.p)
        self.assertLess(dip, 0.05)
        self.assertTrue(0.7 <= pk <= 1.5 and exp > 10)
        self.assertGreater(ac.burst_dip(refractory_train(20, 3600, 0.0, self.rng), FS, self.p)[0], 0.7)

    def test_labels(self):
        b = dict(ref=3.0, snr=8.0, burst_dip=0.05, burst_peak_ms=1.1, burst_exp=500.0)
        rows = [b, dict(b, burst_dip=0.2), dict(b, burst_dip=0.6), dict(b, snr=4.0), dict(b, burst_exp=3.0),
                dict(b, ref=0.03, isi_mode_ms=1.25), dict(b, ptp_uv=30), dict(b, negative=False)]
        m = pd.DataFrame([dict(metric_row(cluster_id=i), **r) for i, r in enumerate(rows)])
        L = ac.label_units(m, self.p)
        self.assertEqual(list(L.label), ['good', 'good', 'mua', 'mua', 'mua', 'good', 'mua', 'noise'])
        self.assertEqual([bool(x) for x in L.review[:2]], [False, True])                # a shallow dip goes to review
        old = ac.label_units(m)                                                          # off unless switched on
        self.assertEqual(list(old.label[:6]), ['mua'] * 5 + ['unsure'])


class TestNeuropixelsEndToEnd(unittest.TestCase):
    """Two-shank NP2 folder, 49 saved channels (the last is sync), int16 at 3.03 uV per count."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        rng = np.random.default_rng(3)
        pos, sh = np2_layout()
        nch, T = len(pos), int(60 * FS)
        dat = rng.normal(0, 3, (T, nch)).astype(np.float32)
        tt = np.arange(-30, 60)
        shape = -np.exp(-(tt / 6.0) ** 2) + 0.35 * np.exp(-((tt - 15) / 12.0) ** 2)
        # one unit per shank at the same depth, each also seen a little smaller on the other shank: their
        # waveforms correlate (> 0.9), so only the shank rule keeps them from being compared
        self.sh = sh
        self.peaks = [int(np.flatnonzero((sh == s) & (pos[:, 1] == 75))[0]) for s in (1, 2)]
        fall = [60 * np.exp(-ac.channel_distance(pos, sh, pk) / 25) for pk in self.peaks]
        trains = []
        for u in (0, 1):
            t = refractory_train(12, 59, 2.0, rng)
            trains.append(t[(t > 200) & (t < T - 200)])
            for s in trains[u]:
                dat[s - 30:s + 60] += shape[:, None] * (fall[u] + 0.85 * fall[1 - u])[None]
        full = np.c_[dat, rng.integers(0, 2, T) * 64]
        self.bin = os.path.join(self.d, 'run_g0_tcat.imec0.ap.bin')
        full.astype(np.int16).tofile(self.bin)
        with open(self.bin[:-4] + '.meta', 'w') as f:
            f.write('imAiRangeMax=0.62\nimMaxInt=2048\nimChan0apGain=100\n')
        st, cl = np.concatenate(trains), np.repeat([0, 1], [len(t) for t in trains])
        o = np.argsort(st, kind='stable')
        st, cl = st[o], cl[o]
        save = lambda n, x: np.save(os.path.join(self.d, n), x)
        save('spike_times.npy', st)
        save('spike_clusters.npy', cl.astype(np.int32))
        save('spike_templates.npy', cl.astype(np.int32))
        save('amplitudes.npy', np.ones(len(st)))
        save('channel_positions.npy', pos)
        save('channel_shanks.npy', sh.astype(float))
        save('channel_map.npy', np.arange(nch))
        save('similar_templates.npy', np.array([[1, .95], [.95, 1]], np.float32))
        save('pc_features.npy', rng.normal(size=(len(st), 3, 4)).astype(np.float32))
        with open(os.path.join(self.d, 'params.py'), 'w') as f:
            f.write("n_channels_dat = %d\nsample_rate = 30000\ndat_path = [%r]\n" % (nch + 1, self.bin))
        pd.DataFrame({'time_s': [1.0], 'sample': [30000], 'event': ['playback_block'], 'polarity': ['']}).to_csv(
            os.path.join(self.d, 'events.csv'), index=False)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_run(self):
        out = os.path.join(self.d, 'elsewhere')
        before = set(os.listdir(self.d))
        res = ac.auto_curate(self.d, out_dir=out, write_phy=False, progress=False)
        self.assertEqual(set(os.listdir(self.d)) - before, {'elsewhere'})
        m, lab = res['metrics'], res['labels']
        self.assertEqual(list(m.peak_ch), self.peaks)
        self.assertEqual(list(m['shank']), [1, 2])
        # 60 counts x 1.3 (trough to peak) x 3.03 uV, less a little for the filter: 0.195 would give ~15
        self.assertTrue(((m.ptp_uv > 150) & (m.ptp_uv < 280)).all(), m.ptp_uv.tolist())
        self.assertTrue((m.stim_2_4_n == 0).all())                 # playback_block is not stim
        self.assertEqual(list(lab.label), ['good', 'good'])
        self.assertEqual(list(lab.action), ['', ''])
        wf = np.load(os.path.join(out, 'waveforms.npz'))['wf']
        self.assertGreater(ac.wf_corr(wf[0], wf[1]), 0.9)            # alike, but on different shanks: never compared
        n = [(np.ptp(w, 0)[self.sh == s] > 0.3 * np.ptp(w, 0).max()).sum() for w, s in zip(wf, (1, 2))]
        self.assertEqual(list(m.footprint_ch), n)                  # channels of its own shank only
        self.assertEqual((len(res['merge3']), len(res['merge_pairs'])), (0, 0))
        self.assertIn('shank 2, y 75 um', lab.note[1])
        os.remove(self.bin[:-4] + '.meta')
        with self.assertRaises(ValueError):
            ac.auto_curate(self.d, out_dir=out, write_phy=False, progress=False)


if __name__ == '__main__':
    unittest.main()
