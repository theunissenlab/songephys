import os
import tempfile
import unittest

import numpy as np

from songephys.npx.blank import blank_file, blank_windows_inplace

FS, NI_FS = 30000, 10000


class TestBlank(unittest.TestCase):
    def test_line_and_untouched_outside(self):
        x = np.tile(np.arange(1000, dtype=np.int16)[:, None], (1, 3))
        y = x.copy(); y[495:520, :2] = 9000
        y[495:520, 2] = 64
        w = blank_windows_inplace(y, [500], -15, 60, 2)
        self.assertEqual(w.tolist(), [[485, 560]])
        np.testing.assert_allclose(y[:, :2], x[:, :2], atol=3)       # ramp restored
        np.testing.assert_array_equal(y[:485], x[:485])
        self.assertTrue((y[495:520, 2] == 64).all())                 # sync channel untouched

    def test_edges_and_merge(self):
        y = np.full((300, 2), 7, np.int16)
        w = blank_windows_inplace(y, [5, 100, 130, 298], -15, 60, 2)
        self.assertEqual(w.tolist(), [[0, 65], [85, 190], [283, 300]])
        self.assertTrue((y == 7).all())

    def test_file_uses_probe_clock(self):
        """The probe clock is 1 ms ahead of NI by the end: pulses are still blanked where they are."""
        rng = np.random.default_rng(0)
        T, drift = 20, 5e-5
        n = int(T * FS); ap = rng.integers(-20, 20, (n, 4)).astype(np.int16)
        ni = np.zeros((T * NI_FS, 2), np.int16)
        ap[:, 3] = 0
        for k in range(T):
            a = int(round((k + .25) * (1 + drift) * FS)); ap[a:a + FS // 2, 3] = 64
            ni[int((k + .25) * NI_FS):int((k + .75) * NI_FS), 1] |= 128
        truth = []
        for t in (3.1, 18.6):
            ni[int(round(t * NI_FS)):int(round(t * NI_FS)) + 2, 1] |= 1
            a = int(round(t * (1 + drift) * FS)); ap[a:a + 30, :3] = 5000; truth.append(a)
        with tempfile.TemporaryDirectory() as d:
            f = lambda x: os.path.join(d, x)
            ni.tofile(f('r_t0.nidq.bin')); ap.tofile(f('r_t0.imec0.ap.bin'))
            open(f('r_t0.nidq.meta'), 'w').write('typeThis=nidq\nniSampRate=%d\nnSavedChans=2\nfileSizeBytes=%d\n'
                                                 'snsMnMaXaDw=0,0,1,1\nsyncNiChan=7\n' % (NI_FS, ni.nbytes))
            open(f('r_t0.imec0.ap.meta'), 'w').write('typeThis=imec\nimSampRate=%d\nnSavedChans=4\nfileSizeBytes=%d\n' % (FS, ap.nbytes))
            win, n_p = blank_file(f('r_t0.nidq.bin'), f('r_t0.imec0.ap.bin'), f('out.bin'), 0, [-0.5, 2.0], chunk_s=3)
            y = np.fromfile(f('out.bin'), np.int16).reshape(-1, 4)
            np.testing.assert_array_equal(np.fromfile(f('r_t0.imec0.ap.bin'), np.int16).reshape(-1, 4), ap)
        self.assertEqual(n_p, 2)
        np.testing.assert_allclose(win.start_sample, np.array(truth) - 15, atol=3)
        self.assertLess(np.abs(y[:, :3]).max(), 100)
        np.testing.assert_array_equal(y[:, 3], ap[:, 3])
        keep = np.ones(n, bool)
        for a, b in win[['start_sample', 'stop_sample']].values: keep[a:b] = False
        np.testing.assert_array_equal(y[keep], ap[keep])


if __name__ == '__main__':
    unittest.main()
