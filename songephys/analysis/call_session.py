"""Per-session settings for the call notebooks and scripts (notebooks/ra_calls), for any bird.

A session is named by its folder in ``<project>/sites`` (with or without ``_g0``) or by the path of its
site_config.yaml. The paths come from the site config; everything that depends on the birds, the microphones
or the clustering is in ``<session>_calls.yaml`` next to the NWB. Write a first version of it with

    python -m songephys.analysis.call_session <session or site_config.yaml>

Nothing here opens the NWB.
"""
import glob
import os
import sys

from ..format.io import load_yaml
from ..npx.config import BirdConfig

ANALYSIS_ROOT = os.environ.get('SONGEPHYS_ANALYSIS', r'E:\Analysis')   # holds <area>/<bird>/sites/<session>_g0

DEFAULTS = dict(
    OUT_ROOT=None,
    MIC=None, OTHER_MICS=[], CALLERS=None, OWN=None, MIN_CORR=0.5, WRITE_TAGS=False, SPEC={},
    SPLITS={}, MERGES=[], DROP=[], RENAME={}, CALLER={},
    PRE_TYPES=None, SPLIT=None, CALL_TYPES=None, NEXT_SPLIT=None, EXCHANGES=[])

TEMPLATE = '''\
# Call-analysis settings for {session}. Read by notebooks/ra_calls (songephys/analysis/call_session.py).
# soundsep channels (it orders the microphones by name): {channels}

# --- microphones and birds: CHECK THESE against the recording notes ---
MIC: {mic}            # microphone for the review plots, and for all calls when CALLERS is null
OTHER_MICS: [{others}]
CALLERS: null         # null = calls of all birds pooled. To separate them, one entry per bird, the implanted bird first:
# CALLERS:            # (the key starts the call-type names: Fa, Fb, ... Ma, Mb, ...; other channels are ignored)
#   F: {{bird: {bird}, channel: 0, mic: {mic}, name: female}}
#   M: {{bird: PARTNER, channel: 1, mic: PARTNER_MIC, name: male}}
OWN: null             # key of the implanted bird (null = the first one in CALLERS)

# --- 02 clustering ---
MIN_CORR: 0.5         # -1 = every segment gets a call type (only if the user says all segments are calls)
WRITE_TAGS: false     # true = 02 writes the call types into the NWB as soundsep tags
SPLITS: {{}}            # {{cluster id: {{min_cluster_size: 8, epsilon: 0.2}}}}
MERGES: []            # groups of cluster ids that are one call type, e.g. [[2, 6, 7], [4, 3]]; the first id is kept
DROP: []              # cluster ids that are not calls
RENAME: {{}}            # {{cluster id (first of its MERGES group): name}}, e.g. {{113: Mshort}}

# --- 03 responses and 04 rastermap (null / [] = default or skipped) ---
PRE_TYPES: null       # call types scanned for pre-call activity (null = all)
SPLIT: null           # 03: split a type by the next call, e.g. [b, [a, null]] (null inside = any call)
CALL_TYPES: null      # 04: call types shown (null = every type with at least 10 calls)
NEXT_SPLIT: null      # 04: [type, next type, near s, far s], e.g. [Mshort, Fa, 0.5, 1.0]
EXCHANGES: []         # 04: zooms on back-and-forth calling, e.g. [[Fa, Mshort, [mic_female, mic_male]]]

# OUT_ROOT: analysis/call_analysis  # where the outputs go, relative to the project folder; the default is call_analysis
# SPEC: {{fmax: 8000}}  # spectrogram overrides; the default 300-5000 Hz suits NI audio sampled at 10.6 kHz
'''


def find_site(name, root=None):
    """site_config.yaml of a session: a path to it (or to its folder), or the session's folder name in any project."""
    root = root or ANALYSIS_ROOT
    name = str(name)
    if os.path.isdir(name):
        name = os.path.join(name, 'site_config.yaml')
    if name.lower().endswith(('.yaml', '.yml')):
        if not os.path.exists(name):
            raise FileNotFoundError(name)
        return os.path.abspath(name)
    pattern = os.path.join(glob.escape(root), '*', '*', 'sites', glob.escape(name))
    hits = [p for end in ('', '_g0') for p in glob.glob(os.path.join(pattern + end, 'site_config.yaml'))]
    if len(hits) != 1:
        raise FileNotFoundError('%s site configs for session %r under %s%s. Give the path of its site_config.yaml.' % (
            len(hits) or 'no', name, root, ': ' + ', '.join(hits) if hits else ''))
    return hits[0]


def paths(site, session=None):
    """dict(SESSION, SITE_CONFIG, NWB, OUT_ROOT, SETTINGS) of one session. OUT_ROOT is <project>/call_analysis,
    where the project is the folder that holds ``sites`` (or the NWB's own folder if there is none), unless the settings
    file has an OUT_ROOT (a path relative to the project folder, or a full one)."""
    config = find_site(site)
    cfg = BirdConfig(config)
    if session is None:
        if len(cfg.sessions) != 1:
            raise ValueError('%s has several sessions, name one: %s' % (config, cfg.sessions))
        session = cfg.sessions[0]
    elif session not in cfg.sessions:
        raise ValueError('%r is not in %s: %s' % (session, config, cfg.sessions))
    nwb = os.path.abspath(str(cfg.nwb_path(session)))
    parts = nwb.split(os.sep)
    low = [p.lower() for p in parts]
    project = os.sep.join(parts[:len(low) - 1 - low[::-1].index('sites')]) if 'sites' in low else os.path.dirname(nwb)
    settings = os.path.splitext(nwb)[0] + '_calls.yaml'
    out = (load_yaml(settings) or {}).get('OUT_ROOT') if os.path.exists(settings) else None
    return dict(SESSION=session, SITE_CONFIG=config, NWB=nwb, SETTINGS=settings,
                OUT_ROOT=os.path.normpath(os.path.join(project, out or 'call_analysis')))


def load(site, session=None):
    """Paths and settings of one session, with DEFAULTS for what the settings file leaves out."""
    p = paths(site, session)
    if not os.path.exists(p['SETTINGS']):
        raise FileNotFoundError('%s does not exist. Create it with\n  python -m songephys.analysis.call_session "%s"\n'
                                'then check the microphones and birds in it.' % (p['SETTINGS'], p['SITE_CONFIG']))
    s = load_yaml(p['SETTINGS']) or {}
    unknown = sorted(set(s) - set(DEFAULTS))
    if unknown:
        raise ValueError('unknown settings in %s: %s' % (p['SETTINGS'], unknown))
    # "null" for a list / dict setting means the same as leaving it out
    out = {k: (s[k] if s.get(k) is not None else (type(v)() if isinstance(v, (list, dict)) else v)) for k, v in DEFAULTS.items()}
    if not out['MIC']:
        raise ValueError('MIC is not set in %s' % p['SETTINGS'])
    for k, c in (out['CALLERS'] or {}).items():
        missing = {'bird', 'channel', 'mic'} - set(c)
        if missing:
            raise ValueError('CALLERS %s in %s lacks %s' % (k, p['SETTINGS'], sorted(missing)))
    if out['CALLERS']:
        out['OWN'] = out['OWN'] or list(out['CALLERS'])[0]
        if out['OWN'] not in out['CALLERS']:
            raise ValueError('OWN %r is not one of CALLERS in %s' % (out['OWN'], p['SETTINGS']))
    return dict(out, **p)


def caller_name(settings, key):
    """Word for a caller in figures and folder names: its ``name``, else female / male for F / M, else the key."""
    return (settings['CALLERS'] or {}).get(key, {}).get('name') or {'F': 'female', 'M': 'male'}.get(key, key)


def soundsep_channels(cfg):
    """The analog channels in soundsep's order: 'audio' first, then by name."""
    return sorted(cfg['ni']['analog'].values(), key=lambda n: (n != 'audio', n))


def write_template(site, session=None):
    """Write a first <session>_calls.yaml (never overwrites one). Returns its path."""
    p = paths(site, session)
    cfg = BirdConfig(p['SITE_CONFIG'])
    ch = soundsep_channels(cfg)
    mics = [m for m in ch if not m.endswith('_copy')] or ch
    text = TEMPLATE.format(session=p['SESSION'], bird=cfg.bird, mic=mics[0], others=', '.join(mics[1:]),
                           channels=', '.join('%d = %s' % x for x in enumerate(ch)))
    with open(p['SETTINGS'], 'x', encoding='utf8') as f:
        f.write(text)
    return p['SETTINGS']


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    try:
        print('wrote', write_template(*sys.argv[1:]))
    except FileExistsError as e:
        sys.exit('%s already exists; edit it instead' % e.filename)
