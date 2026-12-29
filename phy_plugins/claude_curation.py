"""phy plugin: step through the auto-curation suggestions and accept them with one key.

The suggestions come from ``song auto-curate`` (songephys.postprocess.auto_curate):
``cluster_claude_label.tsv``, ``cluster_claude_action.tsv`` and ``cluster_claude_note.tsv``
in the sort folder, which phy also shows as columns. The plugin never writes those
files, or any file: every change goes through phy's own move / merge actions, so it
is in phy's undo history (ctrl+z) and is only saved when you save in phy (ctrl+s).

Install
-------
In ``~/.phy/phy_config.py``::

    c.Plugins.dirs = [r'G:\\Code\\songephys\\phy_plugins']
    c.TemplateGUI.plugins = ['EventAlignedPlugin', 'ClaudeCurationPlugin']

The first time, a "ClaudeView" panel opens on the right; after that phy remembers
the layout (View > New view > ClaudeView brings it back if you close it).

Menu "Claude" (all also in the panel)
-------------------------------------
* ctrl+shift+n / ctrl+shift+p   next / previous unit in the review queue that is still
  open (not labelled yet, not merged away). A unit with a merge or duplicate suggestion
  is selected together with its partner, so the CCG and waveform views show the pair.
* ctrl+shift+a   accept the suggested label (good / mua / noise) for the selected units.
  "unsure" has no phy group, so it is left for you.
* ctrl+shift+g   accept the suggested merge: the selected unit and its "merge N"
  partner, or two selected units that are suggested partners ("merge?" needs both
  selected, so the decision is yours).
* "Accept all confident labels" (menu only, asks first): labels every unit that is
  still unsorted, has no REVIEW flag and no merge / split suggestion, as suggested.
  One undo step per label (good / mua / noise).

Suggestions belong to Kilosort's original cluster ids. After a merge or split phy
gives the result a new id; the panel then shows the suggestions of the clusters its
spikes came from.
"""

import csv
import logging
import os

import numpy as np

logger = logging.getLogger('phy')

GROUPS = ('good', 'mua', 'noise')
COLOURS = {'good': '#1a7f37', 'mua': '#9a6700', 'noise': '#6e7781', 'unsure': '#0969da',
           'unsorted': '#8c959f'}
SHORTCUTS = {'next_review': 'ctrl+shift+n', 'previous_review': 'ctrl+shift+p',
             'accept_label': 'ctrl+shift+a', 'accept_merge': 'ctrl+shift+g'}


# -----------------------------------------------------------------------------
# Pure functions (no Qt), testable on their own
# -----------------------------------------------------------------------------

def read_column(path):
    """cluster_<x>.tsv -> {cluster_id: value} ('' for empty cells)."""
    out = {}
    with open(path, newline='', encoding='utf8') as f:
        rows = csv.reader(f, delimiter='\t')
        next(rows, None)
        for r in rows:
            if r and r[0].strip():
                out[int(r[0])] = r[1] if len(r) > 1 else ''
    return out


def split_note(note):
    """'reason; reason; REVIEW: question' -> ('reason; reason', 'question')."""
    i = note.find('REVIEW:')
    if i < 0:
        return note.strip(), ''
    return note[:i].strip().rstrip(';').strip(), note[i + len('REVIEW:'):].strip()


def parse_action(action):
    """'merge 5, merge? 7, duplicate of 9, split?' -> [('merge', 5), ('merge?', 7),
    ('duplicate', 9), ('split?', None)]."""
    out = []
    for part in (s.strip() for s in (action or '').split(',')):
        if not part:
            continue
        if part.startswith('duplicate of '):
            out.append(('duplicate', int(part.split()[-1])))
        elif part.startswith('merge? '):
            out.append(('merge?', int(part.split()[-1])))
        elif part.startswith('merge '):
            out.append(('merge', int(part.split()[-1])))
        else:
            out.append((part, None))
    return out


def load_suggestions(phy_dir):
    """{cluster_id: dict(label, action, note, reasons, review, queue, partners)}, or {}
    when the sort has no cluster_claude_*.tsv. The review queue name (the first question)
    comes from claude_qc/labels.csv when it belongs to the same run, otherwise it is the
    whole REVIEW text."""
    cols = {}
    for c in ('label', 'action', 'note'):
        p = os.path.join(phy_dir, 'cluster_claude_%s.tsv' % c)
        cols[c] = read_column(p) if os.path.exists(p) else {}
    if not cols['label']:
        return {}
    queues = {}
    lp = os.path.join(phy_dir, 'claude_qc', 'labels.csv')
    if os.path.exists(lp):
        with open(lp, newline='', encoding='utf8') as f:
            for r in csv.DictReader(f):
                if r.get('review'):
                    queues[int(r['cluster_id'])] = (r.get('note', ''), r['review'].split('; ')[0])
    out = {}
    for cid, label in cols['label'].items():
        note = cols['note'].get(cid, '')
        reasons, review = split_note(note)
        q = queues.get(cid)
        queue = q[1] if q and q[0] == note else review
        action = cols['action'].get(cid, '')
        out[cid] = dict(label=label, action=action, note=note, reasons=reasons, review=review,
                        queue=queue, partners=parse_action(action))
    return out


def review_order(sugg):
    """Review units, biggest question first (as in report.html), then by id."""
    rev = [c for c, s in sugg.items() if s['review']]
    size = {}
    for c in rev:
        size[sugg[c]['queue']] = size.get(sugg[c]['queue'], 0) + 1
    return sorted(rev, key=lambda c: (-size[sugg[c]['queue']], sugg[c]['queue'], c))


def is_open(cid, existing, group_of):
    """Still to decide: the original cluster is unchanged (phy gives merged / split
    clusters new ids) and has no phy group yet."""
    return cid in existing and group_of(cid) in (None, '', 'unsorted')


def step_queue(order, pos, step, open_fn):
    """Index of the next (step=+1) or previous (-1) open unit from pos, or None."""
    i = pos + step
    while 0 <= i < len(order):
        if open_fn(order[i]):
            return i
        i += step
    return None


def partners_present(cid, sugg, existing, kinds=('merge', 'merge?', 'duplicate')):
    """Partners of cid (by suggestion) that still exist as clusters."""
    return [o for k, o in sugg.get(cid, {}).get('partners', []) if k in kinds and o in existing]


def bulk_plan(sugg, existing, group_of):
    """{label: [ids]} for every unsorted, unchanged unit with no REVIEW flag and no merge or
    split suggestion (a duplicate is fine: its label is already noise)."""
    plan = {}
    for c, s in sorted(sugg.items()):
        if s['review'] or s['label'] not in GROUPS or not is_open(c, existing, group_of):
            continue
        if any(k != 'duplicate' for k, _ in s['partners']):
            continue
        plan.setdefault(s['label'], []).append(c)
    return plan


def label_plan(selected, sugg, origins_of):
    """{label: [ids]} for the selected clusters, plus a list of messages for the ones
    left alone. A merged cluster takes its origins' label when they agree."""
    plan, skipped = {}, []
    for c in selected:
        labs = {sugg[o]['label'] for o in origins_of(c) if o in sugg}
        if len(labs) != 1:
            skipped.append('%d: %s' % (c, 'no suggestion' if not labs else 'its parts disagree (%s)' % ', '.join(sorted(labs))))
            continue
        lab = labs.pop()
        if lab not in GROUPS:
            skipped.append('%d: suggestion is "%s", decide yourself' % (c, lab))
            continue
        plan.setdefault(lab, []).append(c)
    return plan, skipped


def merge_plan(selected, sugg, existing):
    """Clusters to merge, or (None, why). One selected unit: its single confident 'merge'
    partner. Several: merged only if each one is a suggested merge / merge? partner of
    another selected one."""
    sel = [c for c in selected if c in existing]
    if len(sel) == 1:
        c = sel[0]
        sure = partners_present(c, sugg, existing, ('merge',))
        if len(sure) == 1:
            return [c, sure[0]], None
        maybe = partners_present(c, sugg, existing, ('merge?',))
        if maybe:
            return None, '%d has merge? partners (%s): select the pair you want, then accept' % (
                c, ', '.join(map(str, maybe)))
        if partners_present(c, sugg, existing, ('duplicate',)):
            return None, '%d is a duplicate: do not merge, accept its label (noise) instead' % c
        return None, '%d has no merge suggestion' % c
    if len(sel) < 2:
        return None, 'select a unit with a merge suggestion'
    pairs = {(c, o) for c in sel for k, o in sugg.get(c, {}).get('partners', []) if k in ('merge', 'merge?')}
    for c in sel:
        if not any((c, o) in pairs or (o, c) in pairs for o in sel if o != c):
            return None, '%d is not a suggested merge partner of the others' % c
    return sel, None


def _esc(s):
    return (str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))


def _badge(label):
    return ('<span style="background:%s;color:white">&nbsp;%s&nbsp;</span>'
            % (COLOURS.get(label, '#57606a'), _esc(label or '?')))


def panel_html(selected, sugg, origins_of, group_of, progress):
    """HTML for the panel: queue progress, then each selected cluster's suggestion."""
    k = SHORTCUTS
    h = ['<p style="color:#57606a">%s<br><b>%s</b> next &middot; <b>%s</b> previous &middot; '
         '<b>%s</b> accept label &middot; <b>%s</b> accept merge</p>'
         % (_esc(progress), k['next_review'], k['previous_review'], k['accept_label'], k['accept_merge'])]
    if not sugg:
        return '<p>No cluster_claude_*.tsv in this sort: run <code>song auto-curate</code> first.</p>'
    for c in selected:
        org = [o for o in origins_of(c) if o in sugg]
        grp = group_of(c) or 'unsorted'
        head = '<h3>%d &nbsp;<span style="font-weight:normal;color:#57606a">phy: %s</span></h3>' % (c, _esc(grp))
        if org != [c]:
            head += '<p style="color:#57606a">made from %s</p>' % (', '.join(map(str, org)) or 'unknown clusters')
        h.append(head)
        for o in org:
            s = sugg[o]
            t = '<p>%s%s %s' % ('<b>%d</b> ' % o if org != [c] else '', _badge(s['label']),
                                '&nbsp;<b>%s</b>' % _esc(s['action']) if s['action'] else '')
            t += '<br>%s' % _esc(s['reasons'])
            if s['review']:
                t += '<br><span style="color:#cf222e"><b>REVIEW:</b> %s</span>' % _esc(s['review'])
            h.append(t + '</p>')
    if not selected:
        h.append('<p>Select a cluster, or press %s for the first unit to review.</p>' % k['next_review'])
    return '\n'.join(h)


# -----------------------------------------------------------------------------
# phy glue
# -----------------------------------------------------------------------------

try:
    from phy import IPlugin
    from phylib.utils import connect
    from PyQt5.QtWidgets import QTextBrowser
except ImportError:          # the pure functions above work without phy (tests)
    IPlugin, QTextBrowser = object, object


class ClaudeView(QTextBrowser):
    """Suggestion panel (plain Qt text widget)."""

    def __init__(self):
        super().__init__()
        self.setOpenLinks(False)
        self.setStyleSheet('QTextBrowser{background:white;color:#1f2328;font-size:12px;}')


class ClaudeCurationPlugin(IPlugin):
    def attach_to_controller(self, controller):
        state = dict(sugg=load_suggestions(str(controller.dir_path)), pos=-1, views=[])
        state['order'] = review_order(state['sugg'])
        n_orig = int(np.max(list(state['sugg']) or [-1])) + 1
        cache = {}
        if state['sugg']:
            logger.info('Claude suggestions: %d clusters, %d to review.', len(state['sugg']), len(state['order']))

        def sup():
            return controller.supervisor

        def existing():
            return set(int(c) for c in sup().clustering.cluster_ids)

        def group_of(c):
            return sup().cluster_meta.get('group', c)

        def origins_of(c):
            c = int(c)
            if c < n_orig and c in state['sugg']:
                return [c]          # phy never reuses an id: an original id is unchanged
            if c not in cache:
                spikes = sup().clustering.spikes_per_cluster.get(c, [])
                cache[c] = [int(o) for o in np.unique(controller.model.spike_templates[spikes])]
            return cache[c]

        def progress():
            if not state['order']:
                return 'No units flagged for review.'
            ex = existing()
            left = sum(is_open(c, ex, group_of) for c in state['order'])
            return 'Review queue: %d of %d still open' % (left, len(state['order']))

        def refresh(selected=None):
            if not state['views'] or getattr(controller, 'supervisor', None) is None:
                return
            selected = sup().selected if selected is None else selected
            html = panel_html([int(c) for c in selected], state['sugg'], origins_of, group_of, progress())
            for v in state['views']:
                v.setHtml(html)

        def say(msg):
            logger.info('Claude: %s', msg)
            try:
                sup().cluster_view.dock.set_status(msg)
            except Exception:
                pass

        def create_view():
            v = ClaudeView()
            state['views'].append(v)
            refresh([])
            return v

        controller.view_creator['ClaudeView'] = create_view

        def go(step):
            ex = existing()
            i = step_queue(state['order'], state['pos'], step, lambda c: is_open(c, ex, group_of))
            if i is None:
                say('end of the review queue' if step > 0 else 'start of the review queue')
                return
            state['pos'] = i
            c = state['order'][i]
            sup().select([c] + partners_present(c, state['sugg'], ex))
            say('%d: %s' % (c, state['sugg'][c]['queue']))

        def next_review():
            """Select the next open unit in the review queue (with its merge partner)."""
            go(+1)

        def previous_review():
            """Select the previous open unit in the review queue."""
            go(-1)

        def accept_label():
            """Set the phy group of the selected clusters to the suggested label."""
            plan, skipped = label_plan([int(c) for c in sup().selected], state['sugg'], origins_of)
            for lab, ids in plan.items():
                sup().actions.run('move', lab, ids)
            done = ', '.join('%s %s' % (lab, ' '.join(map(str, ids))) for lab, ids in plan.items())
            say('; '.join(([done] if done else []) + skipped) or 'nothing selected')

        def accept_merge():
            """Merge the selected unit with its suggested merge partner."""
            ids, why = merge_plan([int(c) for c in sup().selected], state['sugg'], existing())
            if ids is None:
                say(why)
                return
            sup().actions.run('merge', ids)
            say('merged %s' % ' + '.join(map(str, ids)))

        def accept_all_confident_labels():
            """Label every unsorted unit that has no REVIEW flag and no merge/split suggestion."""
            from phy.gui.qt import prompt, show_box
            plan = bulk_plan(state['sugg'], existing(), group_of)
            n = sum(len(v) for v in plan.values())
            if not n:
                say('no confident unsorted units left')
                return
            counts = ', '.join('%d %s' % (len(plan[k]), k) for k in GROUPS if k in plan)
            answer = show_box(prompt('Label %d units as suggested (%s)?\n\nOnly units that are still unsorted, with no '
                         'REVIEW flag and no merge or split suggestion. Undo with ctrl+z (one step per '
                         'label); nothing is saved until you save in phy.' % (n, counts),
                         buttons=('yes', 'no'), title='Accept confident labels'))
            if answer != 'yes':
                return
            for lab in GROUPS:
                if lab in plan:
                    sup().actions.run('move', lab, plan[lab])
            say('labelled %s' % counts)

        @connect
        def on_gui_ready(sender, gui):
            from phy.gui.actions import Actions
            actions = Actions(gui, name='Claude', menu='Cla&ude', insert_menu_before='&View',
                              default_shortcuts=SHORTCUTS)
            for f in (next_review, previous_review):
                actions.add(f)
            actions.separator()
            for f in (accept_label, accept_merge):
                actions.add(f)
            actions.separator()
            actions.add(accept_all_confident_labels)
            if state['sugg'] and not gui.list_views(ClaudeView):
                gui.create_and_add_view('ClaudeView')
            refresh([])

        @connect
        def on_select(sender, cluster_ids, **kwargs):
            if sender is controller.supervisor:
                refresh(cluster_ids)

        @connect
        def on_cluster(sender, up):
            # after a merge / split phy selects the new clusters without a "select" event
            if sender is controller.supervisor:
                cache.clear()
                refresh([int(c) for c in up.added] if up.added else None)

        @connect
        def on_close_view(view, gui):
            if view in state['views']:
                state['views'].remove(view)
