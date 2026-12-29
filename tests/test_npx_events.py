import unittest

import numpy as np
import pandas as pd

from songephys.npx.events import npx_events_table
from songephys.npx.sync import NIClock

NI_FS, IMEC_FS = 10000.0, 30000.0


def make_clock():
    """Two pieces; imec runs 3 ppm fast and its second piece starts 2 ms later than NI's."""
    off = pd.DataFrame({'smp_nidq': [0, 1000000], 'smp_imap0': [0, 3000060]})
    ni = np.arange(0.5, 200)
    imec = np.where(ni < 100, ni * (1 + 3e-6), 100.002 + (ni - 100) * (1 + 3e-6))
    return NIClock(off, imec, ni, IMEC_FS, NI_FS, 2000000, 6000120)


class TestNPXEvents(unittest.TestCase):
    def test_ni_to_imec_inverts_imec_to_ni(self):
        clock = make_clock()
        t = np.array([0.1, 0.5, 50.3, 99.9, 100.1, 150.7, 199.9])
        np.testing.assert_allclose(clock.imec_to_ni(clock.ni_to_imec(t)), t, atol=1e-9)
        np.testing.assert_allclose(clock.ni_to_imec(150.5), 150.502 + 50.5 * 3e-6, atol=1e-9)

    def test_events_table(self):
        word = np.zeros(2000000, np.int16)
        stims = np.array([10, 11, 12, 150, 151]) * 10000
        for s in stims:
            word[s:s + 2] |= 1
        word[500000:500100] |= 2          # another named line
        word[::10000] |= 1 << 7           # sync: not exported
        clock = make_clock()
        df = npx_events_table(word, NI_FS, IMEC_FS, clock, {0: 'stim', 1: 'PFI1', 2: 'pfi2', 7: 'sync'},
                              stim_bouts=[{'bout': 0, 'polarity': '-', 'current_ua': 500},
                                          {'bout': 1, 'polarity': '+', 'current_ua': 300}])
        assert df.event.value_counts().to_dict() == {'stim': 5, 'pfi1': 1}
        st = df[df.event == 'stim']
        np.testing.assert_allclose(st.time_ni_s, stims / NI_FS)
        np.testing.assert_allclose(st.time_s, clock.ni_to_imec(stims / NI_FS))
        assert list(st.bout) == [0, 0, 0, 1, 1]
        assert list(st.polarity) == ['-'] * 3 + ['+'] * 2
        assert list(st.current_ua) == [500] * 3 + [300] * 2
        np.testing.assert_allclose(st.duration_ms, 0.2)

    def test_no_events(self):
        df = npx_events_table(np.zeros(1000, np.int16), NI_FS, IMEC_FS, make_clock(), {0: 'stim'})
        assert len(df) == 0 and 'time_s' in df


if __name__ == '__main__':
    unittest.main()
