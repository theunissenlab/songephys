import importlib.util
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'phy_plugins', 'claude_curation.py')
_spec = importlib.util.spec_from_file_location('claude_curation', _PATH)
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)


def write_columns(d, rows):
    """rows: {cid: (label, action, note)} -> cluster_claude_*.tsv"""
    for i, col in enumerate(('label', 'action', 'note')):
        with open(os.path.join(d, 'cluster_claude_%s.tsv' % col), 'w', encoding='utf8') as f:
            f.write('cluster_id\tclaude_%s\n' % col)
            for c, r in sorted(rows.items()):
                f.write('%d\t%s\n' % (c, r[i]))


ROWS = {
    0: ('good', '', 'ACG ratio 0.02'),
    1: ('mua', '', 'no refractory period (ACG ratio 0.4)'),
    2: ('noise', 'duplicate of 3', '99% of spikes are second detections of spikes in 3: leave out, do not merge'),
    3: ('good', '', 'ACG ratio 0.01'),
    4: ('good', 'merge 5', 'ACG ratio 0.00; 4 stops as 5 starts'),
    5: ('good', 'merge 4', 'ACG ratio 0.00; 4 stops as 5 starts'),
    6: ('good', 'merge? 7', 'ACG ratio 0.03; REVIEW: merge? needs a decision'),
    7: ('mua', 'merge? 6', 'partly refractory; REVIEW: merge? needs a decision'),
    8: ('unsure', '', 'too few spikes to judge ISI (n=50); REVIEW: too few spikes'),
    9: ('mua', 'split?', 'no refractory period; sub-clusters differ'),
    10: ('noise', '', 'large positive-going spike, ACG peak at 30 ms; REVIEW: positive-going: real unit with double detections, or artefact?'),
}


class TestParsing(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        write_columns(self.d, ROWS)
        self.s = cc.load_suggestions(self.d)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_note_and_action(self):
        self.assertEqual(cc.split_note('a; b; REVIEW: c, d?'), ('a; b', 'c, d?'))
        self.assertEqual(cc.split_note('a; b'), ('a; b', ''))
        self.assertEqual(cc.parse_action('merge 5, merge? 7, duplicate of 9, split?'),
                         [('merge', 5), ('merge?', 7), ('duplicate', 9), ('split?', None)])
        self.assertEqual(self.s[10]['review'], 'positive-going: real unit with double detections, or artefact?')
        self.assertEqual(self.s[4]['partners'], [('merge', 5)])

    def test_no_columns_means_no_suggestions(self):
        e = tempfile.mkdtemp()
        self.assertEqual(cc.load_suggestions(e), {})
        shutil.rmtree(e)

    def test_queue_name_from_labels_csv_of_same_run(self):
        os.makedirs(os.path.join(self.d, 'claude_qc'))
        with open(os.path.join(self.d, 'claude_qc', 'labels.csv'), 'w', encoding='utf8') as f:
            f.write('cluster_id,label,note,review\n')
            f.write('10,noise,"%s","positive-going: real unit with double detections, or artefact?; second q"\n' % ROWS[10][2])
            f.write('8,unsure,"a different note",too few spikes\n')
        s = cc.load_suggestions(self.d)
        self.assertEqual(s[10]['queue'], 'positive-going: real unit with double detections, or artefact?')
        self.assertEqual(s[8]['queue'], 'too few spikes')       # note differs: falls back to the REVIEW text

    def test_review_order_biggest_queue_first(self):
        self.assertEqual(cc.review_order(self.s), [6, 7, 10, 8])


class TestPlans(unittest.TestCase):
    def setUp(self):
        d = tempfile.mkdtemp()
        write_columns(d, ROWS)
        self.s = cc.load_suggestions(d)
        shutil.rmtree(d)
        self.ex = set(ROWS)
        self.groups = {}
        self.g = lambda c: self.groups.get(c)

    def test_queue_steps_over_decided_and_merged_units(self):
        order = cc.review_order(self.s)                      # [6, 7, 10, 8]
        self.groups[7] = 'mua'
        ex = self.ex - {10}                                  # 10 was merged away
        op = lambda c: cc.is_open(c, ex, self.g)
        self.assertEqual(cc.step_queue(order, -1, +1, op), 0)
        self.assertEqual(cc.step_queue(order, 0, +1, op), 3)
        self.assertIsNone(cc.step_queue(order, 3, +1, op))
        self.assertEqual(cc.step_queue(order, 3, -1, op), 0)
        self.groups[6] = 'unsorted'                          # phy's "unsorted" is still open
        self.assertTrue(cc.is_open(6, ex, self.g))

    def test_bulk_plan(self):
        self.groups[0] = 'mua'                               # you already decided 0
        plan = cc.bulk_plan(self.s, self.ex - {3}, self.g)    # 3 no longer exists
        # 2: duplicate, label noise -> included; 4/5 merge, 9 split?, review units -> left out
        self.assertEqual(plan, {'mua': [1], 'noise': [2]})

    def test_label_plan(self):
        origins = lambda c: {20: [4, 5], 21: [1, 3]}.get(c, [c])
        plan, skipped = cc.label_plan([0, 8, 20, 21, 99], self.s, origins)
        self.assertEqual(plan, {'good': [0, 20]})
        self.assertEqual(len(skipped), 3)                    # unsure, disagreeing parts, no suggestion
        self.assertIn('unsure', skipped[0])

    def test_merge_plan(self):
        self.assertEqual(cc.merge_plan([4], self.s, self.ex), ([4, 5], None))
        ids, why = cc.merge_plan([6], self.s, self.ex)       # merge? needs both selected
        self.assertIsNone(ids)
        self.assertIn('select the pair', why)
        self.assertEqual(cc.merge_plan([6, 7], self.s, self.ex), ([6, 7], None))
        self.assertIn('duplicate', cc.merge_plan([2], self.s, self.ex)[1])
        self.assertIsNone(cc.merge_plan([0, 1], self.s, self.ex)[0])
        self.assertIsNone(cc.merge_plan([4], self.s, self.ex - {5})[0])   # partner gone

    def test_panel_html(self):
        h = cc.panel_html([6, 30], self.s, lambda c: [6, 7] if c == 30 else [c], lambda c: None, 'Review queue: 4 of 4 still open')
        self.assertIn('merge? 7', h)
        self.assertIn('made from 6, 7', h)
        self.assertIn('REVIEW:', h)
        self.assertIn('run <code>song auto-curate</code>', cc.panel_html([], {}, None, None, ''))


def _phy_available():
    try:
        import phy  # noqa
        import PyQt5  # noqa
        return True
    except ImportError:
        return False


@unittest.skipUnless(_phy_available(), 'phy not installed')
class TestInPhy(unittest.TestCase):
    """Opens a tiny sort in phy offscreen, with the plugin, and drives it."""

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.cfg = tempfile.mkdtemp()
        rng = np.random.default_rng(0)
        nch, ns, nc, n = 4, 30, 11, 300
        st = np.sort(rng.choice(np.arange(100, 30000 * 20), nc * n, replace=False))
        cl = rng.permutation(np.repeat(np.arange(nc), n))
        np.save(os.path.join(self.d, 'spike_times.npy'), st.astype(np.uint64))
        np.save(os.path.join(self.d, 'spike_templates.npy'), cl.astype(np.int32))
        np.save(os.path.join(self.d, 'amplitudes.npy'), rng.uniform(5, 10, len(st)))
        tm = rng.normal(size=(nc, ns, nch)).astype(np.float32)
        np.save(os.path.join(self.d, 'templates.npy'), tm)
        np.save(os.path.join(self.d, 'channel_map.npy'), np.arange(nch, dtype=np.int32))
        np.save(os.path.join(self.d, 'channel_positions.npy'), np.c_[np.zeros(nch), np.arange(nch) * 20.0])
        np.save(os.path.join(self.d, 'similar_templates.npy'), np.eye(nc, dtype=np.float32))
        np.save(os.path.join(self.d, 'whitening_mat_inv.npy'), np.eye(nch, dtype=np.float32))
        with open(os.path.join(self.d, 'params.py'), 'w') as f:
            f.write("dat_path = 'missing.bin'\nn_channels_dat = %d\ndtype = 'int16'\noffset = 0\n"
                    "sample_rate = 30000.\nhp_filtered = True\n" % nch)
        write_columns(self.d, ROWS)

    def tearDown(self):
        from phy.gui.qt import mock_dialogs
        with mock_dialogs('close'):                         # "close without saving"
            try:
                self.gui.close()
            except Exception:
                pass
        shutil.rmtree(self.d, ignore_errors=True)
        shutil.rmtree(self.cfg, ignore_errors=True)

    def test_plugin_in_phy(self):
        from phy.gui.qt import mock_dialogs
        from phy.apps.template import TemplateController
        from phy.gui.qt import create_app
        from PyQt5.QtWidgets import QApplication
        create_app()
        from phylib.io.model import load_model
        c = TemplateController(model=load_model(os.path.join(self.d, 'params.py')), dir_path=self.d,
                               config_dir=Path(self.cfg), clear_cache=True, clear_state=True, enable_threading=False)
        cc.ClaudeCurationPlugin().attach_to_controller(c)
        self.gui = gui = c.create_gui(default_views=('WaveformView',))
        gui.show()
        s = c.supervisor

        def wait(ms=400):
            import time
            s.block()
            t = time.time()
            while time.time() - t < ms / 1000:
                QApplication.processEvents()
                time.sleep(0.01)
            s.block()
        views = gui.list_views(cc.ClaudeView)
        self.assertEqual(len(views), 1)
        claude = [a for a in gui.actions if a.name == 'Claude'][0]

        claude.run('next_review')                           # 6 with its merge? partner 7
        wait()
        self.assertEqual(sorted(s.selected), [6, 7])
        self.assertIn('merge? needs a decision', views[0].toPlainText())

        claude.run('accept_merge')                          # both selected -> merged
        wait()
        new = max(s.clustering.cluster_ids)
        self.assertNotIn(6, s.clustering.cluster_ids)
        self.assertEqual(s.selected, [new])
        QApplication.processEvents()
        self.assertIn('made from 6, 7', views[0].toPlainText())

        s.select([4])
        wait()
        claude.run('accept_merge')                          # confident merge from one selected unit
        wait()
        self.assertNotIn(4, s.clustering.cluster_ids)
        self.assertNotIn(5, s.clustering.cluster_ids)

        s.select([0])
        wait()
        claude.run('accept_label')
        wait()
        self.assertEqual(s.cluster_meta.get('group', 0), 'good')

        with mock_dialogs('no'):                            # asks first; "no" changes nothing
            claude.run('accept_all_confident_labels')
        wait()
        self.assertIsNone(s.cluster_meta.get('group', 1))
        with mock_dialogs('yes'):
            claude.run('accept_all_confident_labels')
        wait()
        g = {k: s.cluster_meta.get('group', k) for k in (1, 2, 3, 8, 9, 10)}
        self.assertEqual(g, {1: 'mua', 2: 'noise', 3: 'good', 8: None, 9: None, 10: None})

        claude.run('next_review')                           # 6/7 merged away: 10, then 8
        wait()
        self.assertEqual(s.selected, [10])
        s.actions.run('undo')                               # phy's own undo
        wait()
        self.assertIsNone(s.cluster_meta.get('group', 2))         # the last step (noise) is undone
        self.assertEqual(s.cluster_meta.get('group', 3), 'good')


if __name__ == '__main__':
    unittest.main()
