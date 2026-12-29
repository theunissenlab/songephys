"""Track every recording and where it is in the pipeline.

    raw -> backup (NAS) -> site -> sorted -> curated -> nwb -> units -> nwb_backup

Status is read from the files on disk each scan, so it does not go stale:

* Recordings are found by walking the raw roots: Intan sessions (a folder with
  ``info.rhd`` or ``*.rhd``), SpikeGLX runs (``<run>_g<N>`` with ``.meta`` files or
  ``_imec<N>`` folders) and FeedbackPlease audio days (``*_session_settings.ini``).
  A recording's subfolders belong to it (e.g. an Intan session's Audio/ and Video/).
* backup: every file of the recording is on the NAS mirror with the same size
  (``song datasets verify`` also compares hashes). The NAS side of each raw root is
  walked too, so recordings that only live on the NAS (local copy freed) still show.
* Sites are folders under the analysis roots holding ``site_config.yaml``. A site is
  linked to its recordings through its config: an Intan site's ``filelist``
  (``<session>/info.rhd``), a Neuropixels bird config's ``sessions`` (``<run>_g<gate>``)
  or ``hq_audio.audio_dir``.
* sorted: Kilosort output (``spike_times.npy``) somewhere in a linked site.
  curated: phy has saved (``cluster_info.tsv``, or ``cluster_group.tsv`` written after
  the sort). nwb: a ``.nwb`` in the site (or the bird config's ``nwb_dir``).
  units: that NWB holds a units table. nwb_backup: the NWBs are on the NAS mirror.

The tracker stores only what it cannot see again in ``tracker_state.json`` (when each
stage was first seen done, hash verifications, recordings that have disappeared), and
your notes and overrides live in ``tracker.yaml``. Each scan also writes
``tracker_status.csv`` next to it.
"""
import csv
import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

STAGES = ['raw', 'backup', 'site', 'sorted', 'curated', 'nwb', 'units', 'nwb_backup']
DONE = ('ok', 'n/a')
DEFAULT_TRACKER = Path.home() / '.songephys' / 'tracker.yaml'
DEFAULT_EXCLUDE = ['$RECYCLE.BIN', 'System Volume Information', '.phy', '__pycache__',
                   '_appdata', '@eaDir', '#recycle', '.Trash*']
KINDS = ['spikeglx', 'intan', 'feedbackplease']
# stages that do not apply to a kind unless a site links to the recording
AUDIO_ONLY_SKIP = ['site', 'sorted', 'curated', 'nwb', 'units', 'nwb_backup']
NWB_BUSY_S = 120   # an NWB written this recently may still be open for writing; don't open it


# ---------------------------------------------------------------- config / state

TEMPLATE = """\
# songephys dataset tracker (song datasets --help)
#
# Folders searched for raw recordings (Intan sessions, SpikeGLX runs, FeedbackPlease days)
raw_roots:
{raw}
# Recording kinds to track (any of intan, spikeglx, feedbackplease)
kinds: [intan, spikeglx, feedbackplease]
# Folders searched for sites (folders holding site_config.yaml)
analysis_roots:
{analysis}
# NAS mirror: a local folder -> the NAS folder that holds the same tree. A file
# E:\\Ephys\\AIV\\Bird\\x.dat is expected at <nas>\\Ephys\\AIV\\Bird\\x.dat with the mapping
# 'E:\\': '<nas>'. Use the share path (\\\\NAS\\share\\...) or a mapped drive letter.
nas_mirror:
{mirror}
# Also walk the NAS side of each raw root, to list recordings that only live on the NAS
scan_nas: true
# Folder names skipped while walking (glob patterns)
exclude: {exclude}

# Notes and overrides per recording. Keys are recording ids (as in `song datasets status`)
# or glob patterns; every matching key applies, in file order.
#   skip:   stages that do not apply (shown as n/a), e.g. [sorted, curated, units]
#   ignore: true to hide a recording
#   notes:  free text, shown by `song datasets show` and in the CSV
datasets: {{}}
#  Turq48m__261120_noephys:
#    skip: [sorted, curated, units]
#    notes: audio only, probe removed
#  ProbeTest_*:
#    ignore: true
"""


def write_template(path, raw_roots, analysis_roots, nas=None):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    roots = [str(r) for r in list(raw_roots) + list(analysis_roots)]
    mirror = {}
    if nas:
        anchors = {Path(r).anchor for r in roots}
        if len(anchors) == 1 and next(iter(anchors)):
            mirror[next(iter(anchors))] = str(nas)
        else:
            for r in roots:
                mirror[r] = str(Path(nas) / Path(r).name)

    def ylist(xs):
        return '\n'.join(f"  - {_yq(x)}" for x in xs) or '  []'

    text = TEMPLATE.format(
        raw=ylist(raw_roots), analysis=ylist(analysis_roots),
        mirror='\n'.join(f"  {_yq(k)}: {_yq(v)}" for k, v in mirror.items()) or "  {}   # e.g. 'E:\\': '\\\\UGREEN\\lab'",
        exclude=json.dumps(DEFAULT_EXCLUDE))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


def _yq(s):
    return "'" + str(s).replace("'", "''") + "'"


def load_config(path):
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault('raw_roots', [])
    cfg.setdefault('analysis_roots', [])
    cfg['nas_mirror'] = cfg.get('nas_mirror') or {}
    cfg.setdefault('scan_nas', True)
    cfg['exclude'] = cfg.get('exclude') or DEFAULT_EXCLUDE
    cfg['datasets'] = cfg.get('datasets') or {}
    cfg['kinds'] = cfg.get('kinds') or KINDS
    return cfg


def state_path(tracker_path):
    return Path(tracker_path).with_name('tracker_state.json')


def csv_path(tracker_path):
    return Path(tracker_path).with_name('tracker_status.csv')


def load_state(tracker_path):
    p = state_path(tracker_path)
    if p.exists():
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    return {'recordings': {}, 'last_scan': None}


def save_state(tracker_path, state):
    p = state_path(tracker_path)
    tmp = p.with_suffix('.json.partial')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=1, sort_keys=True)
    os.replace(tmp, p)


def overrides_for(cfg, rec_id, name):
    out = {'skip': [], 'ignore': False, 'notes': ''}
    for key, ov in cfg['datasets'].items():
        if fnmatch.fnmatchcase(rec_id, str(key)) or fnmatch.fnmatchcase(name, str(key)):
            ov = ov or {}
            out['skip'] += list(ov.get('skip') or [])
            out['ignore'] = bool(ov.get('ignore', out['ignore']))
            if ov.get('notes'):
                out['notes'] = (out['notes'] + ' ' + str(ov['notes'])).strip()
    return out


# ---------------------------------------------------------------- paths / NAS mirror

def _norm(p):
    return os.path.normcase(os.path.normpath(os.path.abspath(str(p))))


def _under(path, prefix):
    """Remainder of `path` below `prefix` ('' if equal), or None. Both normalised."""
    if path == prefix:
        return ''
    pre = prefix if prefix.endswith(os.sep) else prefix + os.sep
    return path[len(pre):] if path.startswith(pre) else None


class Mirror(object):
    """Maps local folders to their copies on the NAS (and back)."""

    def __init__(self, mapping):
        self.pairs = [(str(k), str(v)) for k, v in (mapping or {}).items()]
        self._reachable = {}

    def _map(self, path, src_i):
        p = _norm(path)
        best = None
        for pair in self.pairs:
            rest = _under(p, _norm(pair[src_i]))
            if rest is not None and (best is None or len(pair[src_i]) > len(best[0][src_i])):
                best = (pair, rest)
        if best is None:
            return None
        base = best[0][1 - src_i]
        # keep the remainder's original case: take it from the un-normalised path
        raw = os.path.normpath(os.path.abspath(str(path)))
        rest = raw[len(raw) - len(best[1]):] if best[1] else ''
        return os.path.join(base, rest) if rest else os.path.normpath(base)

    def nas_path(self, local):
        return self._map(local, 0)

    def local_path(self, nas):
        return self._map(nas, 1)

    def nas_root_for(self, local):
        p = _norm(local)
        hits = [(k, v) for k, v in self.pairs if _under(p, _norm(k)) is not None]
        return max(hits, key=lambda kv: len(_norm(kv[0])))[1] if hits else None

    def reachable(self, local):
        """Is the NAS folder for this local path online? (cached per scan)"""
        root = self.nas_root_for(local)
        if root is None:
            return False
        if root not in self._reachable:
            self._reachable[root] = os.path.isdir(root)
        return self._reachable[root]


def list_files(top):
    """{relative posix path: size} of every file under `top` ({} if it doesn't exist)."""
    out = {}
    stack = [('', str(top))]
    while stack:
        rel, d = stack.pop()
        try:
            it = os.scandir(d)
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            continue
        with it:
            for e in it:
                r = f"{rel}/{e.name}" if rel else e.name
                try:
                    if e.is_dir(follow_symlinks=False):
                        stack.append((r, e.path))
                    elif e.is_file():
                        out[r] = e.stat().st_size
                except OSError:
                    continue
    return out


def compare_copy(local_files, nas_files):
    """(status, detail) of the NAS copy against the local file list."""
    n = len(local_files)
    if not nas_files:
        return 'no', 'not on NAS'
    missing = [r for r in local_files if r not in nas_files]
    differ = [r for r, s in local_files.items() if r in nas_files and nas_files[r] != s]
    if not missing and not differ:
        return 'ok', f'{n} files'
    detail = f'{n - len(missing) - len(differ)}/{n} files on NAS'
    if missing:
        detail += f', {len(missing)} missing (e.g. {missing[0]})'
    if differ:
        detail += f', {len(differ)} differ in size (e.g. {differ[0]})'
    return 'part', detail


# ---------------------------------------------------------------- recordings

_DATE_RE = re.compile(r'(?<!\d)(\d{8}|\d{6})(?!\d)')


def parse_date(name):
    """First YYYYMMDD or YYMMDD in a name, as ISO date (None if none)."""
    for m in _DATE_RE.finditer(name):
        s = m.group(1)
        try:
            d = dt.datetime.strptime(s, '%Y%m%d' if len(s) == 8 else '%y%m%d').date()
        except ValueError:
            continue
        if 2000 <= d.year <= 2100:
            return d.isoformat()
    return None


_FP_SESSION_RE = re.compile(r'_\d{8}_\d{6}_session_settings\.ini$')


def detect_kind(name, dirnames, filenames, kinds=KINDS):
    if 'spikeglx' in kinds and re.search(r'_g\d+$', name) and (
            any(f.endswith('.meta') for f in filenames) or any(re.search(r'_imec\d+$', d) for d in dirnames)):
        return 'spikeglx'
    if 'intan' in kinds and ('info.rhd' in filenames or any(f.lower().endswith('.rhd') for f in filenames)):
        return 'intan'
    # FeedbackPlease writes <bird>_<YYYYMMDD>_<HHMMSS>_session_settings.ini per session; an
    # untimestamped <bird>_session_settings.ini is the bird's settings, not a recording
    if 'feedbackplease' in kinds and any(_FP_SESSION_RE.search(f) for f in filenames):
        return 'feedbackplease'
    return None


def _excluded(name, patterns):
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def walk_recordings(top, kinds=KINDS, exclude=DEFAULT_EXCLUDE, skip=()):
    """Yield (folder, kind) for every recording under `top`. `skip`: normalised folders not
    to enter (recordings already known)."""
    skip = set(skip)
    for dirpath, dirnames, filenames in os.walk(str(top)):
        if _norm(dirpath) in skip:
            dirnames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if not _excluded(d, exclude))
        kind = detect_kind(os.path.basename(dirpath), dirnames, filenames, kinds)
        if kind:
            yield dirpath, kind
            dirnames[:] = []   # a recording's subfolders belong to it


@dataclass
class Recording:
    name: str
    kind: str
    path: str            # local path (may not exist any more if only the NAS copy is left)
    root: str            # raw root it was found under (local)
    id: str = ''
    files: dict = field(default_factory=dict, repr=False)      # local {rel: size}
    nas_path: str = None
    nas_files: dict = field(default_factory=dict, repr=False)
    local: bool = True
    status: dict = field(default_factory=dict)
    detail: dict = field(default_factory=dict)
    sites: list = field(default_factory=list)
    notes: str = ''

    @property
    def group(self):
        rel = Path(os.path.relpath(self.path, self.root)).parts[:-1]
        return '/'.join([Path(self.root).name or str(self.root)] + list(rel[:2]))

    @property
    def date(self):
        return parse_date(self.name) or (parse_date(Path(self.path).parent.name)
                                         if self.kind == 'feedbackplease' else None)

    @property
    def size(self):
        return sum((self.files or self.nas_files).values())

    @property
    def n_files(self):
        return len(self.files or self.nas_files)

    @property
    def next(self):
        for s in STAGES:
            if self.status.get(s) not in DONE:
                return s
        return 'done'


def assign_ids(recs):
    """id = folder name (FeedbackPlease days: <bird>/<date>); the path below the root
    where that would collide."""
    def base(r):
        return f"{Path(r.path).parent.name}/{r.name}" if r.kind == 'feedbackplease' else r.name
    counts = {}
    for r in recs:
        counts[base(r)] = counts.get(base(r), 0) + 1
    for r in recs:
        b = base(r)
        r.id = b if counts[b] == 1 else Path(r.root).name + '/' + Path(os.path.relpath(r.path, r.root)).as_posix()


def discover_recordings(cfg, mirror):
    recs, by_path = [], {}
    for root in cfg['raw_roots']:
        if not os.path.isdir(root):
            continue
        for d, kind in walk_recordings(root, cfg['kinds'], cfg['exclude']):
            r = Recording(name=os.path.basename(d), kind=kind, path=os.path.normpath(d), root=str(root))
            r.files = list_files(d)
            recs.append(r)
            by_path[_norm(d)] = r
    if cfg['scan_nas']:
        for root in cfg['raw_roots']:
            nas_root = mirror.nas_path(root)
            if not nas_root or not mirror.reachable(root) or not os.path.isdir(nas_root):
                continue
            known = {_norm(mirror.nas_path(r.path)) for r in recs if mirror.nas_path(r.path)}
            for d, kind in walk_recordings(nas_root, cfg['kinds'], cfg['exclude'], skip=known):
                local = mirror.local_path(d)
                if local is None or _norm(local) in by_path:
                    continue
                r = Recording(name=os.path.basename(d), kind=kind, path=os.path.normpath(local),
                              root=str(root), local=False)
                recs.append(r)
                by_path[_norm(local)] = r
    assign_ids(recs)
    return recs


# ---------------------------------------------------------------- sites

@dataclass
class Sort:
    path: str
    sorted_at: float
    curated: bool


@dataclass
class Nwb:
    path: str
    size: int
    modified: float
    units: object        # True / False / None (couldn't check)


@dataclass
class Site:
    name: str
    path: str
    kind: str                                      # npx / intan / other
    links: dict = field(default_factory=dict)      # recording name -> keys that mark its outputs
    link_paths: list = field(default_factory=list) # recording folders named in the config
    sorts: list = field(default_factory=list)
    nwbs: list = field(default_factory=list)
    error: str = None

    def outputs_for(self, rec_name, items):
        """The sorts/NWBs of this site that belong to a linked recording: those whose path
        names it, or all of them if none names any linked recording."""
        def keys_in(item):
            rel = os.path.relpath(item.path, self.path)
            return {n for n, keys in self.links.items() if any(k in rel for k in keys)}
        named = [(it, keys_in(it)) for it in items]
        if self.kind == 'npx':   # outputs always name their run (catgt_<run>, <session>.nwb)
            return [it for it, k in named if rec_name in k]
        if not any(k for _, k in named):
            return list(items)
        return [it for it, k in named if rec_name in k or not k]


def load_site_config(path):
    with open(path, encoding='utf-8') as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def site_links(cfg):
    """(kind, {recording name: [keys]}, [paths]) from a site_config.yaml."""
    paths = []
    hq = (cfg.get('hq_audio') or {}) if isinstance(cfg.get('hq_audio'), dict) else {}
    if hq.get('audio_dir'):
        paths.append(str(hq['audio_dir']))
    if cfg.get('raw_dir') and isinstance(cfg.get('sessions'), dict):
        links = {}
        for s, sc in cfg['sessions'].items():
            gate = str((sc or {}).get('gate', '0')).split(',')[0]
            links[f'{s}_g{gate}'] = [str(s)]
        return 'npx', links, paths
    if cfg.get('filelist'):
        names = {re.split(r'[\\/]', str(f))[0] for f in cfg['filelist']}
        return 'intan', {n: [n] for n in sorted(names) if n}, paths
    return 'other', {}, paths


def is_curated(ks_dir, sorted_at):
    ks_dir = Path(ks_dir)
    if (ks_dir / 'cluster_info.tsv').exists():   # written by phy on save
        return True
    g = ks_dir / 'cluster_group.tsv'
    return g.exists() and g.stat().st_mtime - sorted_at > 120


def nwb_has_units(path):
    """True/False, or None if it can't be checked now (being written, locked, no h5py)."""
    try:
        if time.time() - os.path.getmtime(path) < NWB_BUSY_S:
            return None
        import h5py
        with h5py.File(path, 'r') as f:
            return 'units' in f and 'id' in f['units'] and f['units']['id'].shape[0] > 0
    except Exception:
        return None


def find_sorts(site_dir, exclude, max_depth=6):
    out = []
    base_depth = str(site_dir).rstrip('\\/').count(os.sep)
    for dirpath, dirnames, filenames in os.walk(str(site_dir)):
        dirnames[:] = [d for d in dirnames if not _excluded(d, exclude)]
        if dirpath.count(os.sep) - base_depth >= max_depth:
            dirnames[:] = []
        if 'spike_times.npy' in filenames:
            t = os.path.getmtime(os.path.join(dirpath, 'spike_times.npy'))
            out.append(Sort(path=os.path.normpath(dirpath), sorted_at=t, curated=is_curated(dirpath, t)))
    return sorted(out, key=lambda s: s.path)


def find_nwbs(site_dir, cfg, check_units=True):
    dirs = [str(site_dir)]
    if isinstance(cfg, dict) and cfg.get('nwb_dir'):
        dirs.append(str(cfg['nwb_dir']))
    seen, out = set(), []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if not f.lower().endswith('.nwb') or f.lower().endswith(('_temp.nwb', '.partial.nwb')):
                continue
            if _norm(p) in seen or not os.path.isfile(p):
                continue
            seen.add(_norm(p))
            st = os.stat(p)
            out.append(Nwb(path=os.path.normpath(p), size=st.st_size, modified=st.st_mtime,
                           units=nwb_has_units(p) if check_units else None))
    return out


def discover_sites(cfg, check_units=True):
    sites = []
    for root in cfg['analysis_roots']:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(str(root)):
            dirnames[:] = sorted(d for d in dirnames if not _excluded(d, cfg['exclude']))
            if 'site_config.yaml' not in filenames:
                continue
            dirnames[:] = []   # outputs below a site are found by find_sorts / find_nwbs
            site = Site(name=os.path.basename(dirpath), path=os.path.normpath(dirpath), kind='other')
            try:
                scfg = load_site_config(os.path.join(dirpath, 'site_config.yaml'))
                site.kind, site.links, site.link_paths = site_links(scfg)
            except Exception as e:   # keep going: a broken config is reported, not fatal
                scfg, site.error = {}, f'{type(e).__name__}: {e}'
            site.sorts = find_sorts(dirpath, cfg['exclude'])
            site.nwbs = find_nwbs(dirpath, scfg, check_units)
            if site.kind == 'npx':   # nwb_dir may be shared: keep this config's sessions only
                keys = [k for ks in site.links.values() for k in ks]
                site.nwbs = [n for n in site.nwbs if any(k in os.path.basename(n.path) for k in keys)]
            sites.append(site)
    return sites


# ---------------------------------------------------------------- scan

def _today():
    return dt.date.today().isoformat()


def scan(tracker_path, check_units=True, progress=None):
    """Scan everything; returns (recordings, sites, state). Updates and saves the state and
    writes the CSV."""
    say = progress or (lambda msg: None)
    cfg = load_config(tracker_path)
    state = load_state(tracker_path)
    mirror = Mirror(cfg['nas_mirror'])

    say('finding recordings')
    recs = discover_recordings(cfg, mirror)
    say(f'found {len(recs)} recordings; finding sites')
    sites = discover_sites(cfg, check_units)
    say(f'found {len(sites)} sites; checking the NAS')

    by_name = {}
    for r in recs:
        by_name.setdefault(r.name, []).append(r)
    for site in sites:
        names = set(site.links)
        for lp in site.link_paths:
            for r in recs:
                if _under(_norm(lp), _norm(r.path)) is not None or _under(_norm(r.path), _norm(lp)) is not None:
                    names.add(r.name)
                    site.links.setdefault(r.name, [r.name])
        for n in names:
            for r in by_name.get(n, []):
                r.sites.append(site)

    # forget recordings under a root that was removed from raw_roots (not "missing": untracked)
    # or of a kind no longer tracked
    roots = {_norm(x) for x in cfg['raw_roots']}
    for rid in [k for k, s in state['recordings'].items()
                if _norm(s.get('root', '')) not in roots or s.get('kind') not in cfg['kinds']]:
        del state['recordings'][rid]

    # same folder found under a new id (ids change when name collisions come or go): drop the old
    seen_ids = {r.id for r in recs}
    seen_paths = {_norm(r.path) for r in recs}
    for rid in [k for k, s in state['recordings'].items()
                if k not in seen_ids and _norm(s.get('path', '')) in seen_paths]:
        del state['recordings'][rid]

    # recordings seen before that are no longer anywhere
    for rid, s in state['recordings'].items():
        if rid in seen_ids or s.get('ignored'):
            continue
        r = Recording(name=s['name'], kind=s['kind'], path=s['path'], root=s['root'], id=rid, local=False)
        r.sites = [site for site in sites if r.name in site.links]
        recs.append(r)

    for r in recs:
        ov = overrides_for(cfg, r.id, r.name)
        r.notes = ov['notes']
        if ov['ignore']:
            r.status = None
            continue
        _set_status(r, mirror, ov['skip'])

    ignored = [r for r in recs if r.status is None]
    recs = sorted((r for r in recs if r.status is not None), key=lambda r: (r.group, r.date or '', r.id))
    _update_state(state, recs, ignored)
    save_state(tracker_path, state)
    write_csv(csv_path(tracker_path), recs, state)
    return recs, sites, state


def _set_status(r, mirror, skip):
    st, det = r.status, r.detail
    nas = mirror.nas_path(r.path)
    r.nas_path = nas
    online = nas is not None and mirror.reachable(r.path)
    if online:
        r.nas_files = list_files(nas)

    # raw + backup
    if r.local:
        st['raw'] = 'ok'
        det['raw'] = f'{len(r.files)} files, {fmt_size(r.size)}'
        if nas is None:
            st['backup'], det['backup'] = '?', 'not under any nas_mirror folder'
        elif not online:
            st['backup'], det['backup'] = '?', f'NAS offline ({mirror.nas_root_for(r.path)})'
        else:
            st['backup'], det['backup'] = compare_copy(r.files, r.nas_files)
    elif online and r.nas_files:
        st['raw'], det['raw'] = 'nas', 'only on the NAS (local copy removed)'
        st['backup'], det['backup'] = 'ok', f'{len(r.nas_files)} files'
    elif online:
        st['raw'], det['raw'] = 'MISSING', f'seen before at {r.path}; not found locally or on the NAS'
        st['backup'] = 'no'
    else:
        st['raw'], det['raw'] = '?', 'not found locally; NAS offline'
        st['backup'] = '?'

    # processing, from the linked sites
    sorts = [s for site in r.sites for s in site.outputs_for(r.name, site.sorts)]
    nwbs = [n for site in r.sites for n in site.outputs_for(r.name, site.nwbs)]
    st['site'] = 'ok' if r.sites else 'no'
    det['site'] = ', '.join(s.name for s in r.sites)
    st['sorted'] = 'ok' if sorts else 'no'
    det['sorted'] = ', '.join(os.path.relpath(s.path, _site_of(r, s).path) for s in sorts)
    st['curated'] = 'ok' if any(s.curated for s in sorts) else 'no'
    st['nwb'] = 'ok' if nwbs else 'no'
    det['nwb'] = ', '.join(os.path.basename(n.path) for n in nwbs)
    if any(n.units for n in nwbs):
        st['units'] = 'ok'
    elif nwbs and any(n.units is None for n in nwbs):
        st['units'], det['units'] = '?', 'could not open the NWB (in use, just written, or no h5py)'
    else:
        st['units'] = 'no'

    if not nwbs:
        st['nwb_backup'] = 'no'
    else:
        res = []
        for n in nwbs:
            np_ = mirror.nas_path(n.path)
            if np_ is None or not mirror.reachable(n.path):
                res.append('?')
            else:
                try:
                    res.append('ok' if os.path.getsize(np_) == n.size else 'part')
                except OSError:
                    res.append('no')
        st['nwb_backup'] = ('ok' if all(x == 'ok' for x in res) else '?' if '?' in res
                            else 'no' if all(x == 'no' for x in res) else 'part')

    if r.kind == 'feedbackplease' and not r.sites:
        skip = list(skip) + AUDIO_ONLY_SKIP
    for s in skip:
        if s in st:
            st[s] = 'n/a'


def _site_of(r, sort):
    for site in r.sites:
        if _under(_norm(sort.path), _norm(site.path)) is not None:
            return site
    return r.sites[0]


def _update_state(state, recs, ignored):
    today = _today()
    for r in recs:
        s = state['recordings'].setdefault(r.id, {'first_seen': today, 'done': {}})
        s.update(name=r.name, kind=r.kind, path=r.path, root=r.root, group=r.group, date=r.date,
                 size=r.size, n_files=r.n_files)
        s.pop('ignored', None)
        if r.local:
            s['last_seen_local'] = today
        for stage, v in r.status.items():
            if v == 'ok' and stage not in s['done']:
                s['done'][stage] = today
            elif v in ('no', 'MISSING') and stage in s['done']:
                s['done'].pop(stage)   # it was undone (e.g. NWB deleted); record when it returns
    for r in ignored:
        if r.id in state['recordings']:
            state['recordings'][r.id]['ignored'] = True
    state['last_scan'] = dt.datetime.now().isoformat(timespec='seconds')


# ---------------------------------------------------------------- output

def fmt_size(n):
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if n < 1024 or unit == 'TB':
            return f'{n:.0f} {unit}' if unit in ('B', 'KB') else f'{n:.1f} {unit}'
        n /= 1024.0


CSV_FIELDS = (['id', 'group', 'kind', 'date', 'size_gb', 'n_files'] + STAGES +
              ['next', 'sites', 'sorts', 'nwb_files', 'backup_detail', 'verified', 'path', 'nas_path', 'notes'])


def rows(recs, state):
    out = []
    for r in recs:
        s = state['recordings'].get(r.id, {})
        v = s.get('verified') or {}
        row = dict(id=r.id, group=r.group, kind=r.kind, date=r.date or '',
                   size_gb=round(r.size / 1024 ** 3, 2), n_files=r.n_files, next=r.next,
                   sites=';'.join(site.name for site in r.sites),
                   sorts=r.detail.get('sorted', '').replace(', ', ';'),
                   nwb_files=r.detail.get('nwb', '').replace(', ', ';'),
                   backup_detail=r.detail.get('backup', ''),
                   verified=(v.get('date', '') + ('' if v.get('ok', True) else ' FAILED')) if v else '',
                   path=r.path, nas_path=r.nas_path or '', notes=r.notes)
        row.update({k: r.status.get(k, '') for k in STAGES})
        out.append(row)
    return out


def write_csv(path, recs, state):
    tmp = str(path) + '.partial'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows(recs, state))
    os.replace(tmp, path)


def load_csv(tracker_path):
    p = csv_path(tracker_path)
    if not p.exists():
        return None
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- backup / verify

def backup_command(src, dst):
    """Copy a recording folder to the NAS. Never deletes anything on the NAS."""
    if os.name == 'nt':
        return ['robocopy', str(src), str(dst), '/E', '/COPY:DAT', '/DCOPY:T', '/R:2', '/W:5',
                '/NP', '/NDL', '/NFL']
    return ['rsync', '-a', '--partial', '--info=progress2', str(src).rstrip('/') + '/', str(dst).rstrip('/') + '/']


def run_backup(src, dst):
    cmd = backup_command(src, dst)
    os.makedirs(dst, exist_ok=True)
    rc = subprocess.run(cmd).returncode
    ok = rc < 8 if os.name == 'nt' else rc == 0   # robocopy: 0-7 = success
    if not ok:
        raise RuntimeError(f"{cmd[0]} failed with exit code {rc}")
    return rc


def file_hash(path, chunk=8 << 20):
    h = hashlib.blake2b(digest_size=20)
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify(local_dir, nas_dir, progress=None):
    """Hash every local file and its NAS copy. Returns {'ok', 'n_files', 'bytes', 'bad': [...]}"""
    files = list_files(local_dir)
    bad, done = [], 0
    for rel, size in sorted(files.items()):
        lp, np_ = os.path.join(local_dir, rel), os.path.join(nas_dir, rel)
        if progress:
            progress(rel, done, sum(files.values()))
        if not os.path.exists(np_):
            bad.append((rel, 'missing on NAS'))
        elif os.path.getsize(np_) != size:
            bad.append((rel, 'size differs'))
        elif file_hash(lp) != file_hash(np_):
            bad.append((rel, 'content differs'))
        done += size
    return {'ok': not bad, 'n_files': len(files), 'bytes': sum(files.values()), 'bad': bad}


def record_verification(tracker_path, rec_id, result):
    state = load_state(tracker_path)
    s = state['recordings'].setdefault(rec_id, {'done': {}})
    s['verified'] = {'date': _today(), 'ok': result['ok'], 'n_files': result['n_files'],
                     'bytes': result['bytes'], 'method': 'blake2b',
                     'bad': [f'{r}: {why}' for r, why in result['bad'][:20]]}
    save_state(tracker_path, state)
